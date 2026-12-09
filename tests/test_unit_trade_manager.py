import json
import os

from tests.testutil import IsolatedCwdTestCase


class ProfitPercentAggregationTests(IsolatedCwdTestCase):
    """Regression coverage for the 2026-08-06 finding: real trade_stats.json showed
    profit=+$1896 but profit_percent=-49.9% - the aggregate summed each trade's own
    independent % return, which is meaningless across differently-sized positions."""

    def test_positive_total_dollar_profit_never_yields_negative_percent(self):
        import trade_manager as tm

        # Small position, big % loss.
        tm.open_trade(symbol="SMALL-USDT", side="LONG", entry_price=100.0, quantity=1.0, meta={"source": "BOT_RECOMMENDED"})
        tm.close_trade(symbol="SMALL-USDT", exit_price=50.0, reason="sl_hit")  # -50%, -$50

        # Big position, small % win that still nets more dollars.
        tm.open_trade(symbol="BIG-USDT", side="LONG", entry_price=100.0, quantity=100.0, meta={"source": "BOT_RECOMMENDED"})
        tm.close_trade(symbol="BIG-USDT", exit_price=101.0, reason="tp_hit")  # +1%, +$100

        summary = tm.summarize_trade_log()
        self.assertGreater(summary["profit"], 0)
        # Weighted: profit / total_invested = 50 / (100 + 10000) * 100 - must share the
        # dollar figure's sign, unlike the old naive sum-of-percents (-50% + 1% = -49%).
        self.assertGreater(summary["profit_percent"], 0)

    def test_weighted_percent_matches_manual_calculation(self):
        import trade_manager as tm
        from config import DEMO_TAKER_FEE_PCT

        tm.open_trade(symbol="W1-USDT", side="LONG", entry_price=10.0, quantity=10.0, meta={"source": "BOT_RECOMMENDED"})
        tm.close_trade(symbol="W1-USDT", exit_price=11.0, reason="tp_hit")  # gross_profit=10, invested=100
        tm.open_trade(symbol="W2-USDT", side="LONG", entry_price=200.0, quantity=5.0, meta={"source": "BOT_RECOMMENDED"})
        tm.close_trade(symbol="W2-USDT", exit_price=190.0, reason="sl_hit")  # gross_profit=-50, invested=1000

        summary = tm.summarize_trade_log()
        # 2026-08-22: summary["profit_percent"] = summary["profit"] / total_invested,
        # and summary["profit"] is now net of simulated exit fees (funding is 0
        # here - open/close share the same instant in the test, so held_hours
        # rounds to 0) - see close_trade's exit_fee/funding_fee subtraction.
        exit_fee_w1 = 11.0 * 10.0 * (DEMO_TAKER_FEE_PCT / 100.0)
        exit_fee_w2 = 190.0 * 5.0 * (DEMO_TAKER_FEE_PCT / 100.0)
        expected_net_profit = -40.0 - exit_fee_w1 - exit_fee_w2
        self.assertAlmostEqual(summary["profit_usdt"], expected_net_profit, places=4)
        self.assertAlmostEqual(summary["profit_percent"], expected_net_profit / 1100 * 100, places=2)


class RealFeeAndFundingSimulationTests(IsolatedCwdTestCase):
    """2026-08-22: found live - real trading's profit_usdt (-$2.08) never
    subtracted any fee/funding at all while the live account balance had
    actually dropped ~$7.18 from its starting deposit. close_trade/log_
    partial_close/open_trade now simulate the same BingX fee/funding costs
    demo_trade_manager already models (DEMO_TAKER_FEE_PCT/DEMO_FUNDING_RATE_
    PCT_PER_8H, reused directly - real and demo run on the same exchange)."""

    def test_open_trade_records_entry_fee_and_funding_anchor(self):
        import trade_manager as tm
        from config import DEMO_TAKER_FEE_PCT

        tm.open_trade(symbol="FEE-USDT", side="LONG", entry_price=100.0, quantity=2.0, meta={"source": "BOT_RECOMMENDED"})

        trade = tm.get_active_trade("FEE-USDT")
        expected_entry_fee = 100.0 * 2.0 * (DEMO_TAKER_FEE_PCT / 100.0)
        self.assertAlmostEqual(trade["entry_fee"], expected_entry_fee, places=6)
        self.assertIsNotNone(trade["last_funding_at"])

        opens = [e for e in tm.load_trade_log() if e.get("event") == "open" and e.get("symbol") == "FEE-USDT"]
        self.assertAlmostEqual(opens[0]["entry_fee"], expected_entry_fee, places=6)

    def test_close_trade_subtracts_exit_fee_from_gross_profit(self):
        import trade_manager as tm
        from config import DEMO_TAKER_FEE_PCT

        tm.open_trade(symbol="CLOSEFEE-USDT", side="LONG", entry_price=100.0, quantity=2.0, meta={"source": "BOT_RECOMMENDED"})
        result = tm.close_trade(symbol="CLOSEFEE-USDT", exit_price=103.0, reason="tp_hit")

        # gross_profit = (103-100)*2 = 6; exit_fee = 206*taker_fee; funding ~0
        # (no time elapsed within the test).
        expected_exit_fee = 103.0 * 2.0 * (DEMO_TAKER_FEE_PCT / 100.0)
        self.assertAlmostEqual(result["gross_profit"], 6.0, places=6)
        self.assertAlmostEqual(result["exit_fee"], expected_exit_fee, places=6)
        # places=3, not 6 - see the partial-close test's comment on wall-clock
        # timing making funding_fee a hair above 0 sometimes.
        self.assertAlmostEqual(result["profit"], 6.0 - expected_exit_fee, places=3)
        self.assertLess(result["profit"], result["gross_profit"])

    def test_partial_close_subtracts_exit_fee_and_updates_funding_anchor(self):
        import trade_manager as tm
        from config import DEMO_TAKER_FEE_PCT

        tm.open_trade(symbol="PARTFEE-USDT", side="LONG", entry_price=100.0, quantity=10.0, meta={"source": "BOT_RECOMMENDED"})
        result = tm.log_partial_close(symbol="PARTFEE-USDT", exit_price=103.0, quantity=5.5, reason="tp1_hit")

        expected_exit_fee = 103.0 * 5.5 * (DEMO_TAKER_FEE_PCT / 100.0)
        expected_gross = (103.0 - 100.0) * 5.5
        self.assertAlmostEqual(result["gross_profit"], expected_gross, places=6)
        self.assertAlmostEqual(result["exit_fee"], expected_exit_fee, places=6)
        # 2026-08-22: places=3, not 6 - real wall-clock time elapses between
        # open_trade and log_partial_close (no `now` override exists in
        # trade_manager.py), so funding_fee can be a hair above 0 - a strict
        # 1e-6 comparison flaked when the test straddled a second boundary.
        self.assertAlmostEqual(result["profit"], expected_gross - expected_exit_fee, places=3)

        trade = tm.get_active_trade("PARTFEE-USDT")
        self.assertAlmostEqual(trade["quantity"], 4.5, places=6)
        self.assertEqual(trade["last_funding_at"], result["timestamp"])

    def test_summarize_trade_log_tracks_total_fees_and_funding(self):
        import trade_manager as tm
        from config import DEMO_TAKER_FEE_PCT

        tm.open_trade(symbol="TOTFEE-USDT", side="LONG", entry_price=100.0, quantity=2.0, meta={"source": "BOT_RECOMMENDED"})
        tm.close_trade(symbol="TOTFEE-USDT", exit_price=103.0, reason="tp_hit")

        summary = tm.summarize_trade_log()
        entry_fee = 100.0 * 2.0 * (DEMO_TAKER_FEE_PCT / 100.0)
        exit_fee = 103.0 * 2.0 * (DEMO_TAKER_FEE_PCT / 100.0)
        self.assertAlmostEqual(summary["total_fees_usdt"], entry_fee + exit_fee, places=6)
        self.assertGreaterEqual(summary["total_funding_usdt"], 0.0)


class ByStrategyStatsTests(IsolatedCwdTestCase):
    def test_by_strategy_breaks_down_bot_trades_only(self):
        import trade_manager as tm

        tm.open_trade(
            symbol="TF-USDT", side="LONG", entry_price=100.0, quantity=10.0, stop_loss=97.0,
            meta={"source": "BOT_RECOMMENDED", "strategy": "trend_following"},
        )
        tm.close_trade(symbol="TF-USDT", exit_price=103.0, reason="tp_hit")

        tm.open_trade(
            symbol="MO-USDT", side="LONG", entry_price=100.0, quantity=10.0, stop_loss=97.0,
            meta={"source": "BOT_RECOMMENDED", "strategy": "momentum"},
        )
        tm.close_trade(symbol="MO-USDT", exit_price=95.0, reason="sl_hit")

        # An externally-opened trade must never leak into the bot-scoped by_strategy stats.
        tm.open_trade(symbol="EXT-USDT", side="LONG", entry_price=100.0, quantity=10.0, meta={"source": "EXTERNAL"})
        tm.close_trade(symbol="EXT-USDT", exit_price=110.0, reason="manual_close")

        summary = tm.summarize_trade_log()
        self.assertEqual(summary["bot_closed_trades"], 2)
        self.assertIn("trend_following", summary["by_strategy"])
        self.assertIn("momentum", summary["by_strategy"])
        self.assertEqual(summary["by_strategy"]["trend_following"]["closed_trades"], 1)
        self.assertEqual(summary["by_strategy"]["trend_following"]["trade_wins"], 1)
        self.assertEqual(summary["by_strategy"]["momentum"]["trade_losses"], 1)
        self.assertNotIn("unknown", summary["by_strategy"])  # both bot trades tagged a real strategy

    def test_untagged_bot_trade_falls_back_to_unknown_strategy(self):
        import trade_manager as tm

        tm.open_trade(symbol="OLD-USDT", side="LONG", entry_price=100.0, quantity=10.0, stop_loss=97.0, meta={"source": "BOT_RECOMMENDED"})
        tm.close_trade(symbol="OLD-USDT", exit_price=103.0, reason="tp_hit")

        summary = tm.summarize_trade_log()
        self.assertIn("unknown", summary["by_strategy"])
        self.assertEqual(summary["by_strategy"]["unknown"]["closed_trades"], 1)


class RealPerLegAndRunnerStatsParityTests(IsolatedCwdTestCase):
    """2026-08-21: real-trading counterpart to demo_trade_manager's
    PerTradeStatsTests/RunnerExitMixMetricsTests (tests/test_unit_demo_audit.py)
    - same per-leg (TP1 vs runner) and runner-exit-mix fields, bot_-prefixed
    to match this file's existing by_strategy/bot_* convention. See
    REAL_AUTONOMOUS_TRADING_ENABLED in config.py and reconcile_trade_journal's
    "tp1_hit" comment for why this reason string is the one to key off."""

    def _tp1_then_runner_trade(self, symbol, runner_exit_price, runner_reason, strategy="trend_following"):
        import trade_manager as tm

        tm.open_trade(
            symbol=symbol, side="LONG", entry_price=100.0, quantity=10.0, stop_loss=97.0,
            meta={"source": "BOT_RECOMMENDED", "strategy": strategy},
        )
        tm.log_partial_close(symbol=symbol, exit_price=103.0, quantity=7.5, reason="tp1_hit")
        tm.close_trade(symbol=symbol, exit_price=runner_exit_price, reason=runner_reason)

    def test_per_leg_rr_and_profit_split_from_tp1_vs_runner(self):
        import trade_manager as tm

        self._tp1_then_runner_trade("PL1-USDT", runner_exit_price=104.0, runner_reason="trailing_stop_hit")

        summary = tm.summarize_trade_log()
        self.assertEqual(summary["bot_trades_reached_tp1"], 1)
        self.assertEqual(summary["bot_trades_full_stop_before_tp1"], 0)
        self.assertGreater(summary["bot_avg_tp1_leg_profit_usdt"], 0.0)
        self.assertGreater(summary["bot_avg_runner_leg_profit_usdt"], 0.0)
        self.assertEqual(summary["bot_exit_reason_breakdown"].get("tp1_then_trailing_stop"), 1)

    def test_full_stop_before_tp1_gets_its_own_bucket(self):
        import trade_manager as tm

        tm.open_trade(
            symbol="FS1-USDT", side="LONG", entry_price=100.0, quantity=10.0, stop_loss=97.0,
            meta={"source": "BOT_RECOMMENDED", "strategy": "trend_following"},
        )
        tm.close_trade(symbol="FS1-USDT", exit_price=97.0, reason="sl_hit")

        summary = tm.summarize_trade_log()
        self.assertEqual(summary["bot_trades_reached_tp1"], 0)
        self.assertEqual(summary["bot_trades_full_stop_before_tp1"], 1)
        self.assertEqual(summary["bot_exit_reason_breakdown"].get("full_stop_before_tp1"), 1)
        self.assertLess(summary["bot_average_rr_full_stop"], 0.0)

    def test_runner_positive_close_rate_mirrors_win_rate_and_exit_mix_splits(self):
        import trade_manager as tm

        self._tp1_then_runner_trade("RN1-USDT", runner_exit_price=104.0, runner_reason="trailing_stop_hit")
        self._tp1_then_runner_trade("RN2-USDT", runner_exit_price=103.5, runner_reason="momentum_exit_macd")
        self._tp1_then_runner_trade("RN3-USDT", runner_exit_price=100.0, runner_reason="sl_hit")

        summary = tm.summarize_trade_log()
        self.assertEqual(summary["bot_runner_positive_close_rate"], summary["bot_runner_win_rate"])
        self.assertAlmostEqual(summary["bot_runner_trailing_exit_rate_pct"], 100.0 / 3.0, places=1)
        self.assertAlmostEqual(summary["bot_runner_momentum_exit_rate_pct"], 100.0 / 3.0, places=1)
        self.assertGreater(summary["bot_runner_total_profit_usdt"], 0.0)

    def test_by_strategy_breakdown_also_carries_the_per_leg_fields(self):
        """The per-strategy subgroup must get the same enhanced shape as the
        overall bot summary, not just the original simple metrics."""
        import trade_manager as tm

        self._tp1_then_runner_trade("BS1-USDT", runner_exit_price=104.0, runner_reason="trailing_stop_hit", strategy="trend_following")

        summary = tm.summarize_trade_log()
        tf_stats = summary["by_strategy"]["trend_following"]
        self.assertEqual(tf_stats["trades_reached_tp1"], 1)
        self.assertIn("runner_positive_close_rate", tf_stats)
        self.assertIn("exit_reason_breakdown", tf_stats)

    def test_external_trades_never_leak_into_bot_scoped_runner_stats(self):
        import trade_manager as tm

        tm.open_trade(symbol="EXT2-USDT", side="LONG", entry_price=100.0, quantity=10.0, meta={"source": "EXTERNAL"})
        tm.log_partial_close(symbol="EXT2-USDT", exit_price=103.0, quantity=7.5, reason="tp1_hit")
        tm.close_trade(symbol="EXT2-USDT", exit_price=104.0, reason="trailing_stop_hit")

        summary = tm.summarize_trade_log()
        self.assertEqual(summary["bot_trades_reached_tp1"], 0)
        self.assertEqual(summary["bot_runner_wins"], 0)


class InvalidEntryPriceGuardTests(IsolatedCwdTestCase):
    """A close/partial-close computed from entry_price<=0 isn't real P&L (it's just
    exit_price*quantity) - must be flagged and excluded from every real aggregate,
    not silently fabricate profit the way the historical trade_log.json corruption did."""

    def test_close_with_zero_entry_price_is_flagged_and_excluded(self):
        import trade_manager as tm

        tm.open_trade(symbol="ZERO-USDT", side="LONG", entry_price=100.0, quantity=1.0, meta={"source": "BOT_RECOMMENDED"})
        # Simulate the exact historical corruption: entry_price lost/never recorded.
        trades = tm.load_active_trades()
        trades["ZERO-USDT"]["entry_price"] = 0.0
        tm.save_active_trades(trades)

        tm.close_trade(symbol="ZERO-USDT", exit_price=50.0, reason="exchange_position_closed")

        log = tm.load_trade_log()
        close_entry = [e for e in log if e["event"] == "close" and e["symbol"] == "ZERO-USDT"][0]
        self.assertEqual(close_entry["data_quality_issue"], "invalid_entry_price")

        summary = tm.summarize_trade_log()
        self.assertEqual(summary["total_closes"], 0)
        self.assertEqual(summary["profit"], 0.0)
        self.assertEqual(summary["data_quality_issues_excluded"], 1)
        self.assertTrue(os.path.exists(tm.DATA_QUALITY_ERROR_LOG_FILE))

    def test_valid_close_produces_no_data_quality_flag(self):
        import trade_manager as tm

        tm.open_trade(symbol="OK-USDT", side="LONG", entry_price=100.0, quantity=1.0, meta={"source": "BOT_RECOMMENDED"})
        tm.close_trade(symbol="OK-USDT", exit_price=105.0, reason="tp_hit")

        log = tm.load_trade_log()
        close_entry = [e for e in log if e["event"] == "close"][0]
        self.assertIsNone(close_entry["data_quality_issue"])
        summary = tm.summarize_trade_log()
        self.assertEqual(summary["total_closes"], 1)
        self.assertEqual(summary["data_quality_issues_excluded"], 0)


class SyncPositionsRegressionTests(IsolatedCwdTestCase):
    """Regression coverage for the 2026-08-05 bug: sync_positions used to compare the
    exchange's real positionId against our own synthetic bot-generated trade_id, which
    never match - so every bot-opened position eventually got silently reclassified as
    EXTERNAL, losing its real SL/TP and its BOT_RECOMMENDED tag."""

    def test_bot_opened_trade_survives_sync_with_real_exchange_id(self):
        import trade_manager as tm

        tm.add_active_trade("ASR-USDT", {
            "trade_id": "ASR-USDT-1785878012481",  # synthetic, bot-generated
            "symbol": "ASR-USDT",
            "side": "LONG",
            "entry_price": 0.848,
            "quantity": 47.478,
            "stop_loss": 0.837824,
            "take_profits": {"tp1": 0.858176, "tp2": 0.868352, "tp3": None, "tp4": None},
            "meta": {"source": "BOT_RECOMMENDED", "be_moved": False},
        })

        live_positions = [{
            "positionId": "2084749592902197250",  # real exchange id, unrelated string
            "symbol": "ASR-USDT",
            "positionSide": "LONG",
            "positionAmt": "47.478",
            "avgPrice": "0.852",
        }]
        tm.sync_positions(live_positions, {"account_balance": 160.8})

        trade = tm.load_active_trades()["ASR-USDT"]
        self.assertEqual(trade["trade_id"], "ASR-USDT-1785878012481")
        self.assertEqual(trade["stop_loss"], 0.837824)
        self.assertEqual((trade.get("meta") or {}).get("source"), "BOT_RECOMMENDED")

    def test_genuinely_untracked_position_still_gets_registered_external(self):
        import trade_manager as tm

        live_positions = [{
            "positionId": "9999999999",
            "symbol": "NEWSYM-USDT",
            "positionSide": "SHORT",
            "positionAmt": "-10",
            "avgPrice": "1.5",
        }]
        tm.sync_positions(live_positions, {"account_balance": 100.0})

        trades = tm.load_active_trades()
        self.assertIn("NEWSYM-USDT", trades)
        self.assertEqual((trades["NEWSYM-USDT"].get("meta") or {}).get("source"), "EXTERNAL")

    def test_second_sync_call_does_not_duplicate_log_entries(self):
        import trade_manager as tm

        live_positions = [{
            "positionId": "111",
            "symbol": "DUP-USDT",
            "positionSide": "LONG",
            "positionAmt": "5",
            "avgPrice": "2.0",
        }]
        tm.sync_positions(live_positions, {"account_balance": 100.0})
        tm.sync_positions(live_positions, {"account_balance": 100.0})

        log = tm.load_trade_log()
        dup_entries = [e for e in log if e.get("symbol") == "DUP-USDT"]
        self.assertEqual(len(dup_entries), 1)


if __name__ == "__main__":
    import unittest
    unittest.main()
