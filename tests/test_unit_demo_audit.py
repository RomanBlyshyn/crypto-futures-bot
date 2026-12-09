import json
import os

from tests.testutil import IsolatedCwdTestCase


class FeeAndFundingTests(IsolatedCwdTestCase):
    def test_open_trade_charges_entry_fee_immediately(self):
        import demo_trade_manager as dtm

        dtm.get_virtual_balance(1000.0)
        dtm.open_trade(
            symbol="FEE-USDT", side="LONG", entry_price=100.0, quantity=2.0,
            stop_loss=97.0, take_profits={"tp1": 103.0}, leverage=25, margin=8.0,
        )

        open_entry = dtm.load_trade_log()[0]
        # notional = 200, fee = 200*0.0005 = 0.10
        self.assertAlmostEqual(open_entry["entry_fee"], 0.10, places=6)
        self.assertAlmostEqual(dtm.get_virtual_balance(1000.0), 999.90, places=6)

    def test_close_trade_records_fee_breakdown_fields(self):
        import demo_trade_manager as dtm

        dtm.open_trade(
            symbol="FEE2-USDT", side="LONG", entry_price=100.0, quantity=2.0,
            stop_loss=97.0, take_profits={"tp1": 103.0}, leverage=25, margin=8.0,
        )
        dtm.close_trade(symbol="FEE2-USDT", exit_price=103.0, reason="tp1_hit")

        close_entry = [e for e in dtm.load_trade_log() if e["event"] == "close"][0]
        self.assertAlmostEqual(close_entry["gross_profit"], 6.0, places=6)
        self.assertGreater(close_entry["exit_fee"], 0.0)
        self.assertEqual(close_entry["profit"], close_entry["gross_profit"] - close_entry["exit_fee"] - close_entry["funding_fee"])
        self.assertAlmostEqual(close_entry["roi_percent"], close_entry["profit"] / 8.0 * 100.0, places=4)


class LeveragePercentTests(IsolatedCwdTestCase):
    def test_profit_percent_is_unleveraged_price_move_not_scaled_by_leverage(self):
        import demo_trade_manager as dtm

        dtm.open_trade(
            symbol="LEV-USDT", side="LONG", entry_price=100.0, quantity=1.0,
            stop_loss=97.0, take_profits={"tp1": 101.0}, leverage=25, margin=4.0,
        )
        dtm.close_trade(symbol="LEV-USDT", exit_price=101.0, reason="tp1_hit")

        close_entry = [e for e in dtm.load_trade_log() if e["event"] == "close"][0]
        # 1% raw price move - must stay ~1%, never come out scaled by the 25x leverage.
        self.assertAlmostEqual(close_entry["profit_percent"], 1.0, delta=0.05)


class JournalTests(IsolatedCwdTestCase):
    def test_journal_row_created_on_open(self):
        import demo_trade_manager as dtm

        trade = dtm.open_trade(
            symbol="JRN-USDT", side="LONG", entry_price=100.0, quantity=1.0,
            stop_loss=97.0, take_profits={"tp1": 103.0, "tp2": 105.0, "tp3": 107.0}, leverage=25, margin=4.0,
        )
        journal = dtm.load_trade_journal()
        row = journal[trade["trade_id"]]
        self.assertEqual(row["symbol"], "JRN-USDT")
        self.assertEqual(row["status"], "OPEN")
        self.assertEqual(row["tp1_price"], 103.0)
        self.assertIsNone(row["tp1_hit_at"])

    def test_journal_tracks_full_lifecycle_to_close(self):
        import demo_trade_manager as dtm

        trade = dtm.open_trade(
            symbol="JRN2-USDT", side="LONG", entry_price=100.0, quantity=10.0,
            stop_loss=97.0, take_profits={"tp1": 103.0}, leverage=25, margin=4.0,
        )
        trade_id = trade["trade_id"]

        dtm.log_partial_close(symbol="JRN2-USDT", exit_price=103.0, quantity=5.0, reason="tp1_hit")
        dtm.move_stop_to_breakeven("JRN2-USDT", 100.0)
        dtm.close_trade(symbol="JRN2-USDT", exit_price=100.0, reason="sl_hit")

        row = dtm.load_trade_journal()[trade_id]
        self.assertIsNotNone(row["tp1_hit_at"])
        self.assertIsNotNone(row["breakeven_moved_at"])
        self.assertEqual(row["breakeven_stop_price"], 100.0)
        self.assertEqual(row["status"], "CLOSED")
        self.assertEqual(row["close_reason"], "sl_hit")
        self.assertIsNotNone(row["final_profit_usdt"])
        # final_profit_usdt should equal the sum of the tp1 partial profit + the breakeven close (~0)
        self.assertGreater(row["final_profit_usdt"], 0)


class PerTradeStatsTests(IsolatedCwdTestCase):
    def test_profit_factor_expectancy_and_rr(self):
        import demo_trade_manager as dtm

        # Winner: reaches tp1 (partial) then breakeven close - net positive.
        dtm.open_trade(symbol="W-USDT", side="LONG", entry_price=100.0, quantity=10.0, stop_loss=97.0, take_profits={"tp1": 103.0}, leverage=25, margin=4.0)
        dtm.log_partial_close(symbol="W-USDT", exit_price=103.0, quantity=5.5, reason="tp1_hit")
        dtm.close_trade(symbol="W-USDT", exit_price=100.0, reason="sl_hit")

        # Loser: full stop-out, never reaches tp1.
        dtm.open_trade(symbol="L-USDT", side="LONG", entry_price=100.0, quantity=10.0, stop_loss=97.0, take_profits={"tp1": 103.0}, leverage=25, margin=4.0)
        dtm.close_trade(symbol="L-USDT", exit_price=97.0, reason="sl_hit")

        summary = dtm.summarize_trade_log()
        self.assertEqual(summary["closed_trades"], 2)
        self.assertEqual(summary["trade_wins"], 1)
        self.assertEqual(summary["trade_losses"], 1)
        self.assertAlmostEqual(summary["trade_win_rate"], 50.0, places=1)
        self.assertGreater(summary["profit_factor"], 0)
        self.assertAlmostEqual(summary["pct_reached_tp1"], 50.0, places=1)
        self.assertEqual(summary["pct_breakeven_after_tp1"], 100.0)
        self.assertNotEqual(summary["average_rr"], 0.0)

        # Per-leg RR breakdown (2026-08-07): W-USDT reached tp1 (a real tp1 leg +
        # a breakeven runner leg), L-USDT never did (a single full-stop leg) - the
        # blended average_rr alone can't tell these apart, the per-leg fields must.
        self.assertEqual(summary["trades_reached_tp1"], 1)
        self.assertEqual(summary["trades_full_stop_before_tp1"], 1)
        self.assertGreater(summary["average_rr_tp1_leg"], 0.0)
        self.assertAlmostEqual(summary["average_rr_runner_leg"], 0.0, delta=0.05)
        self.assertLess(summary["average_rr_full_stop"], 0.0)

        # Runner efficiency in $ + exit-reason mix (2026-08-07): W-USDT's runner leg
        # closed via "sl_hit" (breakeven, not trailing_stop_hit - be_moved was set but
        # the stop hadn't ratcheted yet) -> bucket "tp1_then_sl_hit". L-USDT never
        # reached tp1 -> "full_stop_before_tp1".
        self.assertGreater(summary["avg_tp1_leg_profit_usdt"], 0.0)
        self.assertAlmostEqual(summary["avg_runner_leg_profit_usdt"], 0.0, delta=0.5)
        self.assertEqual(summary["exit_reason_breakdown"].get("tp1_then_sl_hit"), 1)
        self.assertEqual(summary["exit_reason_breakdown"].get("full_stop_before_tp1"), 1)

        # Runner win/loss/duration/giveback (2026-08-08): W-USDT's runner leg closed
        # at breakeven price (exit==entry) - fees alone make it a tiny net loss, not
        # an exact 0.0, so it counts as a runner loss, not a runner breakeven.
        self.assertEqual(summary["runner_wins"] + summary["runner_losses"] + summary["runner_breakeven"], 1)
        self.assertEqual(summary["runner_losses"], 1)
        self.assertGreaterEqual(summary["average_runner_duration_seconds"], 0.0)
        self.assertGreater(summary["runner_giveback_pct_of_tp1"], 0.0)

        # 2026-08-21: runner_positive_close_rate is the same number as
        # runner_win_rate under an honest name (see _runner_metrics' docstring -
        # it's a profit>0/<0 split, not a predictive-skill measure). W-USDT's
        # runner closed via "sl_hit", not trailing_stop_hit/momentum_exit_*, so
        # neither exit-reason rate should credit it.
        self.assertEqual(summary["runner_positive_close_rate"], summary["runner_win_rate"])
        self.assertEqual(summary["runner_trailing_exit_rate_pct"], 0.0)
        self.assertEqual(summary["runner_momentum_exit_rate_pct"], 0.0)
        self.assertAlmostEqual(summary["runner_median_profit_usdt"], summary["avg_runner_leg_profit_usdt"], delta=0.5)
        self.assertAlmostEqual(summary["runner_total_profit_usdt"], summary["avg_runner_leg_profit_usdt"], delta=0.5)

    def test_timeout_exit_before_tp1_gets_its_own_bucket(self):
        """2026-08-08 Max Holding Time: a pre-TP1 timeout close must not be lumped
        into the generic full_stop_before_tp1 bucket (which implies a real SL hit) -
        it gets its own bucket so the two causes can be told apart in stats."""
        import demo_trade_manager as dtm

        dtm.open_trade(symbol="TIMEOUT-USDT", side="LONG", entry_price=100.0, quantity=10.0, stop_loss=97.0, leverage=25, margin=4.0)
        dtm.close_trade(symbol="TIMEOUT-USDT", exit_price=100.2, reason="timeout_exit")

        summary = dtm.summarize_trade_log()
        self.assertEqual(summary["exit_reason_breakdown"].get("timeout_exit_before_tp1"), 1)
        self.assertIsNone(summary["exit_reason_breakdown"].get("full_stop_before_tp1"))

    def test_max_drawdown_tracks_peak_to_trough_decline(self):
        import demo_trade_manager as dtm

        # Win, then a bigger loss - drawdown should reflect the decline from the peak.
        dtm.open_trade(symbol="DD1-USDT", side="LONG", entry_price=100.0, quantity=10.0, stop_loss=97.0, leverage=25, margin=4.0)
        dtm.close_trade(symbol="DD1-USDT", exit_price=103.0, reason="tp_hit")

        dtm.open_trade(symbol="DD2-USDT", side="LONG", entry_price=100.0, quantity=20.0, stop_loss=97.0, leverage=25, margin=8.0)
        dtm.close_trade(symbol="DD2-USDT", exit_price=97.0, reason="sl_hit")

        summary = dtm.summarize_trade_log()
        self.assertGreater(summary["max_drawdown_usdt"], 0.0)

    def test_max_drawdown_pct_regression_never_exceeds_100_percent(self):
        """Direct regression test for the reported >500% drawdown anomaly: the old
        formula measured drawdown against the peak of cumulative P&L starting at
        0.0 (a tiny number right after the first win), not against the actual
        bankroll - so a later loss bigger than that tiny peak produced a physically
        meaningless >100% figure. Anchoring the equity curve to
        config.DEMO_STARTING_BALANCE_USD (1000.0) fixes this: peak can never be
        smaller than the real starting bankroll, so the ratio can't blow up."""
        import demo_trade_manager as dtm

        # Tiny win first (small peak under the old formula), then a much bigger loss.
        dtm.open_trade(symbol="TINY-USDT", side="LONG", entry_price=100.0, quantity=1.0, stop_loss=97.0, leverage=25, margin=4.0)
        dtm.close_trade(symbol="TINY-USDT", exit_price=100.5, reason="tp_hit")

        dtm.open_trade(symbol="BIGLOSS-USDT", side="LONG", entry_price=100.0, quantity=50.0, stop_loss=97.0, leverage=25, margin=8.0)
        dtm.close_trade(symbol="BIGLOSS-USDT", exit_price=97.0, reason="sl_hit")

        summary = dtm.summarize_trade_log()
        self.assertGreater(summary["max_drawdown_usdt"], 0.0)
        self.assertLessEqual(summary["max_drawdown_pct"], 100.0)

    def test_win_rate_bug_regression_partial_tp_events_dont_inflate_trade_win_rate(self):
        """Direct regression test for the reported anomaly: a trade that hits TP1
        (a 'win' partial event) but is later stopped out for a bigger net loss must
        count as ONE losing trade in trade_win_rate, not contribute an extra win."""
        import demo_trade_manager as dtm

        dtm.open_trade(symbol="REV-USDT", side="LONG", entry_price=100.0, quantity=100.0, stop_loss=90.0, take_profits={"tp1": 101.0}, leverage=25, margin=40.0)
        dtm.log_partial_close(symbol="REV-USDT", exit_price=101.0, quantity=10.0, reason="tp1_hit")  # small partial win
        dtm.close_trade(symbol="REV-USDT", exit_price=90.0, reason="sl_hit")  # big loss on the rest

        summary = dtm.summarize_trade_log()
        self.assertEqual(summary["closed_trades"], 1)
        self.assertEqual(summary["trade_losses"], 1)
        self.assertEqual(summary["trade_wins"], 0)
        # the old event-based "win_rate" field is still allowed to look inflated -
        # that's the exact discrepancy this whole audit exists to expose - but
        # trade_win_rate must reflect the true (single, losing) trade outcome.
        self.assertEqual(summary["trade_win_rate"], 0.0)


class ByStrategyStatsTests(IsolatedCwdTestCase):
    def test_by_strategy_breaks_down_demo_trades(self):
        import demo_trade_manager as dtm

        dtm.open_trade(
            symbol="TF-USDT", side="LONG", entry_price=100.0, quantity=10.0, stop_loss=97.0, leverage=25, margin=4.0,
            meta={"source": "DEMO", "strategy": "trend_following"},
        )
        dtm.close_trade(symbol="TF-USDT", exit_price=103.0, reason="tp_hit")

        dtm.open_trade(
            symbol="MO-USDT", side="LONG", entry_price=100.0, quantity=10.0, stop_loss=97.0, leverage=25, margin=4.0,
            meta={"source": "DEMO", "strategy": "momentum"},
        )
        dtm.close_trade(symbol="MO-USDT", exit_price=95.0, reason="sl_hit")

        summary = dtm.summarize_trade_log()
        self.assertIn("trend_following", summary["by_strategy"])
        self.assertIn("momentum", summary["by_strategy"])
        self.assertEqual(summary["by_strategy"]["trend_following"]["trade_wins"], 1)
        self.assertEqual(summary["by_strategy"]["momentum"]["trade_losses"], 1)


class DataQualityIssueSkipTests(IsolatedCwdTestCase):
    """Regression coverage for the real BANK-USDT incident (a glitched exchange
    tick/candle journaled as a fake +$1865 demo profit) - manage_runner_exits/
    _manage_demo_runner now refuse to act on an implausible price (see
    RUNNER_EXIT_PRICE_SANITY_MAX_DEVIATION_PCT), but this is the defense-in-depth
    layer: if a bad record ever does land in the log, aggregation must not let it
    corrupt every downstream stat."""

    def test_flagged_close_is_excluded_from_aggregates_and_per_trade_stats(self):
        import demo_trade_manager as dtm

        dtm.open_trade(
            symbol="GOOD-USDT", side="LONG", entry_price=100.0, quantity=10.0, stop_loss=97.0,
            leverage=25, margin=4.0, meta={"source": "DEMO"},
        )
        dtm.close_trade(symbol="GOOD-USDT", exit_price=103.0, reason="tp_hit")

        dtm.open_trade(
            symbol="GLITCH-USDT", side="LONG", entry_price=0.04182, quantity=5457.5, stop_loss=0.04182,
            leverage=25, margin=20.0, meta={"source": "DEMO"},
        )
        dtm.close_trade(symbol="GLITCH-USDT", exit_price=0.38383, reason="momentum_exit_macd")

        trade_log = dtm.load_trade_log()
        for entry in trade_log:
            if entry.get("symbol") == "GLITCH-USDT" and entry.get("event") == "close":
                entry["data_quality_issue"] = "implausible_price_glitch"
        dtm.save_trade_log(trade_log)

        summary = dtm.summarize_trade_log()

        self.assertEqual(summary["data_quality_issues_excluded"], 1)
        self.assertEqual(summary["total_closes"], 1)
        # Only GOOD-USDT's real close (gross 30.0, minus its own exit fee) should count -
        # GLITCH-USDT's fake +$1865-shaped profit must not leak into this total at all.
        self.assertLess(summary["profit"], 30.0)
        self.assertGreater(summary["profit"], 29.0)
        self.assertEqual(summary["closed_trades"], 1)
        self.assertEqual(summary["trade_wins"], 1)


class SelfVerificationTests(IsolatedCwdTestCase):
    def test_correct_close_produces_no_verification_errors(self):
        import demo_trade_manager as dtm

        dtm.open_trade(symbol="OK-USDT", side="LONG", entry_price=100.0, quantity=1.0, stop_loss=97.0, leverage=25, margin=4.0)
        dtm.close_trade(symbol="OK-USDT", exit_price=103.0, reason="tp_hit")

        self.assertFalse(os.path.exists(dtm.DEMO_VERIFICATION_ERROR_LOG_FILE))

    def test_verify_fill_flags_incorrect_net_profit(self):
        import demo_trade_manager as dtm

        dtm._verify_fill(
            trade_id="BAD-1", symbol="BAD-USDT", entry_price=100.0, exit_price=103.0,
            quantity=1.0, side="LONG", gross_profit=3.0, exit_fee=0.05, funding_fee=0.0,
            net_profit=999.0,  # deliberately wrong
            profit_percent=3.0, leverage=25,
        )

        self.assertTrue(os.path.exists(dtm.DEMO_VERIFICATION_ERROR_LOG_FILE))
        with open(dtm.DEMO_VERIFICATION_ERROR_LOG_FILE, encoding="utf-8") as f:
            lines = [json.loads(line) for line in f if line.strip()]
        self.assertTrue(any(l["kind"] == "net_profit_mismatch" for l in lines))

    def test_verify_fill_flags_leverage_distorted_percent(self):
        import demo_trade_manager as dtm

        # 1% real price move but profit_percent falsely reported as ~25% (leverage-scaled).
        dtm._verify_fill(
            trade_id="BAD-2", symbol="BAD2-USDT", entry_price=100.0, exit_price=101.0,
            quantity=1.0, side="LONG", gross_profit=1.0, exit_fee=0.0, funding_fee=0.0,
            net_profit=1.0, profit_percent=25.0, leverage=25,
        )

        with open(dtm.DEMO_VERIFICATION_ERROR_LOG_FILE, encoding="utf-8") as f:
            lines = [json.loads(line) for line in f if line.strip()]
        self.assertTrue(any(l["kind"] == "leverage_distorted_percent" for l in lines))

    def test_verify_trade_consistency_detects_journal_drift(self):
        import demo_trade_manager as dtm

        trade = dtm.open_trade(symbol="DRIFT-USDT", side="LONG", entry_price=100.0, quantity=1.0, stop_loss=97.0, leverage=25, margin=4.0)
        dtm.close_trade(symbol="DRIFT-USDT", exit_price=103.0, reason="tp_hit")

        journal = dtm.load_trade_journal()
        journal[trade["trade_id"]]["realized_profit_usdt"] = 99999.0
        dtm.save_trade_journal(journal)

        result = dtm.verify_trade_consistency(trade["trade_id"])
        self.assertFalse(result)
        with open(dtm.DEMO_VERIFICATION_ERROR_LOG_FILE, encoding="utf-8") as f:
            lines = [json.loads(line) for line in f if line.strip()]
        self.assertTrue(any(l["kind"] == "journal_log_drift" for l in lines))


class RunnerExitMixMetricsTests(IsolatedCwdTestCase):
    """2026-08-21: the user pointed out runner_win_rate's near-100% values don't
    prove the runner logic predicts trend continuation well - it's a binary
    profit>0/<0 split, and the breakeven-anchored SL after TP1 structurally caps
    the downside near zero, so it mostly measures the risk-management mechanism
    working. These fields (median/total profit, trailing-vs-momentum exit split)
    are the more honest diagnostics; runner_positive_close_rate is the same
    number as runner_win_rate under a name that doesn't imply predictive skill."""

    def _runner_trade(self, symbol, exit_price, reason):
        import demo_trade_manager as dtm

        dtm.open_trade(symbol=symbol, side="LONG", entry_price=100.0, quantity=10.0, stop_loss=97.0, take_profits={"tp1": 103.0}, leverage=25, margin=4.0)
        dtm.log_partial_close(symbol=symbol, exit_price=103.0, quantity=5.5, reason="tp1_hit")
        dtm.close_trade(symbol=symbol, exit_price=exit_price, reason=reason)

    def test_trailing_and_momentum_exit_rates_split_correctly(self):
        import demo_trade_manager as dtm

        self._runner_trade("TR1-USDT", exit_price=104.0, reason="trailing_stop_hit")
        self._runner_trade("TR2-USDT", exit_price=105.0, reason="trailing_stop_hit")
        self._runner_trade("MOM-USDT", exit_price=103.5, reason="momentum_exit_macd")
        self._runner_trade("SL-USDT", exit_price=100.0, reason="sl_hit")

        summary = dtm.summarize_trade_log()
        self.assertEqual(summary["trades_reached_tp1"], 4)
        # 2/4 trailing, 1/4 momentum, 1/4 neither (sl_hit) - the two rates must
        # not sum to 100% here, since a runner can close for other reasons too.
        self.assertAlmostEqual(summary["runner_trailing_exit_rate_pct"], 50.0, places=1)
        self.assertAlmostEqual(summary["runner_momentum_exit_rate_pct"], 25.0, places=1)

    def test_median_and_total_profit_reflect_the_actual_distribution(self):
        """A single outsized winner should move the mean but not the median -
        this is exactly what makes median more informative than the mean alone
        when eyeballing whether the runner leg's profit is typical or lucky."""
        import demo_trade_manager as dtm

        self._runner_trade("SMALL1-USDT", exit_price=103.5, reason="trailing_stop_hit")
        self._runner_trade("SMALL2-USDT", exit_price=103.6, reason="trailing_stop_hit")
        self._runner_trade("HUGE-USDT", exit_price=150.0, reason="trailing_stop_hit")

        summary = dtm.summarize_trade_log()
        self.assertLess(summary["runner_median_profit_usdt"], summary["avg_runner_leg_profit_usdt"])
        self.assertAlmostEqual(
            summary["runner_total_profit_usdt"],
            summary["avg_runner_leg_profit_usdt"] * summary["trades_reached_tp1"],
            delta=0.5,
        )

    def test_positive_close_rate_mirrors_win_rate_exactly(self):
        import demo_trade_manager as dtm

        self._runner_trade("PCR1-USDT", exit_price=104.0, reason="trailing_stop_hit")
        self._runner_trade("PCR2-USDT", exit_price=100.0, reason="sl_hit")

        summary = dtm.summarize_trade_log()
        self.assertEqual(summary["runner_positive_close_rate"], summary["runner_win_rate"])

    def test_no_runners_yet_defaults_new_fields_to_zero(self):
        import demo_trade_manager as dtm

        dtm.open_trade(symbol="NORUN-USDT", side="LONG", entry_price=100.0, quantity=10.0, stop_loss=97.0, leverage=25, margin=4.0)
        dtm.close_trade(symbol="NORUN-USDT", exit_price=97.0, reason="sl_hit")

        summary = dtm.summarize_trade_log()
        self.assertEqual(summary["trades_reached_tp1"], 0)
        self.assertEqual(summary["runner_positive_close_rate"], 0.0)
        self.assertEqual(summary["runner_median_profit_usdt"], 0.0)
        self.assertEqual(summary["runner_total_profit_usdt"], 0.0)
        self.assertEqual(summary["runner_trailing_exit_rate_pct"], 0.0)
        self.assertEqual(summary["runner_momentum_exit_rate_pct"], 0.0)


if __name__ == "__main__":
    import unittest
    unittest.main()
