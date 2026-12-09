from unittest.mock import MagicMock, patch

from tests.testutil import IsolatedCwdTestCase


class FakeClient:
    def __init__(self, price):
        self.price = price

    def get_ticker(self, symbol):
        return {"price": self.price}


class FakeExecutor:
    def __init__(self, price):
        self.client = FakeClient(price)

    def get_positions(self, symbol=None):
        return []  # position already fully closed on the exchange


def _seed_trade(symbol, side, entry_price, stop_loss, quantity, signal_reason="EMA Trend, RSI"):
    import trade_manager as tm

    tm.open_trade(
        symbol=symbol, side=side, entry_price=entry_price, quantity=quantity, stop_loss=stop_loss,
        meta={"source": "BOT_RECOMMENDED", "signal_reason": signal_reason, "strategy": "trend_following"},
    )


class ReconcileSlDetectionTests(IsolatedCwdTestCase):
    """2026-08-26: reconcile now requires a zero-position reading to persist
    across two separate passes before logging a close (see
    reconcile_trade_journal's own comment - a single flaky get_positions()
    snapshot used to be enough to permanently fake-close a genuinely still-
    open position). These tests call reconcile_trade_journal twice to
    simulate that second confirming pass."""

    def test_price_on_losing_side_of_stop_is_labeled_sl_hit_for_long(self):
        import main
        import trade_manager as tm

        _seed_trade("REC1-USDT", "LONG", entry_price=100.0, stop_loss=97.0, quantity=1.0)
        executor = FakeExecutor(price=96.5)  # below stop -> real SL fill

        with patch.object(main, "_run_sl_postmortem") as mock_postmortem:
            main.reconcile_trade_journal(executor)  # first zero reading - held pending
            main.reconcile_trade_journal(executor)  # confirmed on second pass - closes

        closes = [e for e in tm.load_trade_log() if e.get("event") == "close" and e.get("symbol") == "REC1-USDT"]
        self.assertEqual(len(closes), 1)
        self.assertEqual(closes[0]["reason"], "sl_hit")
        mock_postmortem.assert_called_once()

    def test_price_far_from_stop_falls_back_to_generic_reason_for_long(self):
        import main
        import trade_manager as tm

        _seed_trade("REC2-USDT", "LONG", entry_price=100.0, stop_loss=97.0, quantity=1.0)
        executor = FakeExecutor(price=110.0)  # well above stop -> not an SL fill (manual close etc.)

        with patch.object(main, "_run_sl_postmortem") as mock_postmortem:
            main.reconcile_trade_journal(executor)
            main.reconcile_trade_journal(executor)

        closes = [e for e in tm.load_trade_log() if e.get("event") == "close" and e.get("symbol") == "REC2-USDT"]
        self.assertEqual(len(closes), 1)
        self.assertEqual(closes[0]["reason"], "exchange_position_closed")
        mock_postmortem.assert_not_called()

    def test_price_on_losing_side_of_stop_is_labeled_sl_hit_for_short(self):
        import main
        import trade_manager as tm

        _seed_trade("REC3-USDT", "SHORT", entry_price=100.0, stop_loss=103.0, quantity=1.0)
        executor = FakeExecutor(price=104.0)  # above stop for a SHORT -> real SL fill

        with patch.object(main, "_run_sl_postmortem"):
            main.reconcile_trade_journal(executor)
            main.reconcile_trade_journal(executor)

        closes = [e for e in tm.load_trade_log() if e.get("event") == "close" and e.get("symbol") == "REC3-USDT"]
        self.assertEqual(closes[0]["reason"], "sl_hit")

    def test_single_zero_reading_does_not_close_yet(self):
        """The bug this guards against: 9 real positions were fake-closed
        live off exactly one flaky empty get_positions() snapshot."""
        import main
        import trade_manager as tm

        _seed_trade("REC-SINGLE-USDT", "LONG", entry_price=100.0, stop_loss=97.0, quantity=1.0)
        executor = FakeExecutor(price=96.5)

        with patch.object(main, "_run_sl_postmortem") as mock_postmortem:
            main.reconcile_trade_journal(executor)

        closes = [e for e in tm.load_trade_log() if e.get("event") == "close" and e.get("symbol") == "REC-SINGLE-USDT"]
        self.assertEqual(closes, [])
        mock_postmortem.assert_not_called()
        self.assertIn("REC-SINGLE-USDT", tm.list_active_trades())

    def test_a_real_position_coming_back_clears_the_pending_flag(self):
        """A transient flaky zero reading followed by a normal reading (the
        position was never actually closed) must not carry a stale pending
        flag forward into some future, unrelated zero reading."""
        import main
        import trade_manager as tm

        _seed_trade("REC-RECOVER-USDT", "LONG", entry_price=100.0, stop_loss=97.0, quantity=1.0)

        main.reconcile_trade_journal(FakeExecutor(price=96.5))  # flaky zero - held pending
        alive_executor = FakePartialExecutor(price=101.0, remaining_qty=1.0)
        alive_executor.client = FakeClient(101.0)

        class _AliveNoReduction(FakePartialExecutor):
            def get_positions(self, symbol=None):
                return [{"symbol": "REC-RECOVER-USDT", "positionSide": "LONG", "positionAmt": "1.0"}]

        main.reconcile_trade_journal(_AliveNoReduction(price=101.0, remaining_qty=1.0))

        trade = tm.get_active_trade("REC-RECOVER-USDT")
        self.assertIsNone((trade.get("meta") or {}).get("reconcile_zero_confirm_at"))

        with patch.object(main, "_run_sl_postmortem"):
            main.reconcile_trade_journal(FakeExecutor(price=96.5))  # a fresh, unrelated zero reading

        closes = [e for e in tm.load_trade_log() if e.get("event") == "close" and e.get("symbol") == "REC-RECOVER-USDT"]
        self.assertEqual(closes, [], "the fresh zero reading must start its own confirmation cycle, not reuse the stale one")


class FakePartialExecutor:
    """Reports a reduced (not zero) position - exercises reconcile's partial-
    close branch instead of the full-close branch above."""

    def __init__(self, price, remaining_qty, position_side="LONG"):
        self.client = FakeClient(price)
        self.remaining_qty = remaining_qty
        self.position_side = position_side

    def get_positions(self, symbol=None):
        return [{"symbol": "REC-PARTIAL-USDT", "positionSide": self.position_side, "positionAmt": str(self.remaining_qty)}]


class ReconcilePartialCloseReasonTests(IsolatedCwdTestCase):
    """2026-08-21: a real position's TP1 is the only level that ever gets a
    real exchange trigger order under the current TP structure (see
    reconcile_trade_journal's own comment) - so any qty reduction reconcile
    detects for a bot-opened trade must be tagged "tp1_hit", not the old
    generic "exchange_partial_close", since trade_manager.py's per-leg stats
    (_metrics_for_trade_group) key off this exact string to separate the TP1
    leg from the runner leg."""

    def test_reduced_position_is_logged_as_tp1_hit_not_generic_reason(self):
        import main
        import trade_manager as tm

        _seed_trade("REC-PARTIAL-USDT", "LONG", entry_price=100.0, stop_loss=97.0, quantity=10.0)
        executor = FakePartialExecutor(price=104.0, remaining_qty=2.5)  # 75% filled at TP1

        main.reconcile_trade_journal(executor)

        partials = [e for e in tm.load_trade_log() if e.get("event") == "partial_close" and e.get("symbol") == "REC-PARTIAL-USDT"]
        self.assertEqual(len(partials), 1)
        self.assertEqual(partials[0]["reason"], "tp1_hit")
        self.assertAlmostEqual(partials[0]["quantity"], 7.5, delta=0.01)


class StaleExternalEntryCleanupTests(IsolatedCwdTestCase):
    """2026-08-22: found live - active_trades.json had 61 entries but only 3
    were actually open on the exchange, because reconcile_trade_journal skips
    every non-BOT_RECOMMENDED entry entirely (by design - it never fabricates
    a close/PnL for a trade it didn't place). The 58 stale EXTERNAL entries
    silently blocked autonomous real dispatch on those symbols forever, since
    _maybe_dispatch_real treats "present in the journal" as "already open".
    reconcile_trade_journal must still drop a dead external entry - just
    without logging any close event or touching trade_stats.json."""

    def test_stale_external_entry_with_no_live_position_is_dropped_silently(self):
        """2026-08-26: also now requires two confirming passes - see
        reconcile_trade_journal's own comment (a wrongly-dropped external
        entry would make _maybe_dispatch_real blind to a still-open position
        and risk stacking a second real order on top of it)."""
        import main
        import trade_manager as tm

        tm.open_trade(
            symbol="STALE-EXT-USDT", side="LONG", entry_price=1.0, quantity=10.0, stop_loss=0.9,
            meta={"source": "EXTERNAL"},
        )
        executor = FakeExecutor(price=1.05)  # get_positions() -> [] : nothing live

        main.reconcile_trade_journal(executor)  # first zero reading - held pending
        self.assertIn("STALE-EXT-USDT", tm.list_active_trades())
        main.reconcile_trade_journal(executor)  # confirmed on second pass - dropped

        self.assertNotIn("STALE-EXT-USDT", tm.list_active_trades())
        closes = [
            e for e in tm.load_trade_log()
            if e.get("symbol") == "STALE-EXT-USDT" and e.get("event") in ("close", "partial_close")
        ]
        self.assertEqual(closes, [], "external entry cleanup must not synthesize a close/PnL event")

    def test_external_entry_still_live_on_exchange_is_left_alone(self):
        import main
        import trade_manager as tm

        tm.open_trade(
            symbol="LIVE-EXT-USDT", side="LONG", entry_price=1.0, quantity=10.0, stop_loss=0.9,
            meta={"source": "EXTERNAL"},
        )
        executor = FakePartialExecutor(price=1.05, remaining_qty=10.0)
        executor.get_positions = lambda symbol=None: [
            {"symbol": "LIVE-EXT-USDT", "positionSide": "LONG", "positionAmt": "10.0"}
        ]

        main.reconcile_trade_journal(executor)

        self.assertIn("LIVE-EXT-USDT", tm.list_active_trades())


class ManageActiveTradesSharedFetchTests(IsolatedCwdTestCase):
    """2026-08-22: found live - reconcile_trade_journal, manage_partial_take_
    profits, and manage_auto_breakeven each independently called
    executor.get_positions() at every one of their 4 call sites in main(),
    tripling requests to that endpoint every ~2s during a scan. BingX started
    returning error 100410 ("endpoint trigger frequency limit... disabled
    period") on the live account - plausible root cause of the user's
    reported per-symbol scan slowdown. _manage_active_trades fetches once and
    shares the payload across all 3."""

    def test_fetches_positions_exactly_once_and_shares_it_across_all_three(self):
        import main

        fake_executor = MagicMock()
        fake_executor.get_positions.return_value = []

        with patch.object(main, "reconcile_trade_journal") as mock_reconcile, \
             patch.object(main, "manage_partial_take_profits") as mock_partial, \
             patch.object(main, "manage_auto_breakeven") as mock_be:
            main._manage_active_trades(fake_executor)

        fake_executor.get_positions.assert_called_once()
        shared_payload = fake_executor.get_positions.return_value
        mock_reconcile.assert_called_once_with(fake_executor, shared_payload)
        mock_partial.assert_called_once_with(fake_executor, shared_payload)
        mock_be.assert_called_once_with(fake_executor, shared_payload)

    def test_fetch_failure_still_calls_all_three_so_each_can_warn_independently(self):
        import main

        fake_executor = MagicMock()
        fake_executor.get_positions.side_effect = RuntimeError("rate limited")

        with patch.object(main, "reconcile_trade_journal") as mock_reconcile, \
             patch.object(main, "manage_partial_take_profits") as mock_partial, \
             patch.object(main, "manage_auto_breakeven") as mock_be:
            main._manage_active_trades(fake_executor)

        mock_reconcile.assert_called_once_with(fake_executor, None)
        mock_partial.assert_called_once_with(fake_executor, None)
        mock_be.assert_called_once_with(fake_executor, None)


class RunSlPostmortemTests(IsolatedCwdTestCase):
    def _trade(self, signal_reason="EMA Trend, RSI"):
        return {
            "entry_price": 100.0,
            "stop_loss": 97.0,
            "side": "LONG",
            "opened_at": "2026-08-07T00:00:00Z",
            "trade_id": "PM-1",
            "meta": {"signal_reason": signal_reason, "strategy": "trend_following", "market_regime": "TREND_UP"},
        }

    def test_provider_not_ready_skips_entirely(self):
        import main

        with patch.object(main, "_ai_provider_ready", return_value=False), \
             patch.object(main, "analyze_stop_loss") as mock_analyze:
            main._run_sl_postmortem(None, "PMX-USDT", self._trade())

        mock_analyze.assert_not_called()

    def test_no_known_indicators_in_reason_skips_the_ai_call(self):
        import main

        with patch.object(main, "_ai_provider_ready", return_value=True), \
             patch.object(main, "analyze_stop_loss") as mock_analyze:
            main._run_sl_postmortem(None, "PMY-USDT", self._trade(signal_reason="some custom text"))

        mock_analyze.assert_not_called()

    def test_successful_analysis_is_recorded_in_coin_memory(self):
        import main
        import coin_memory as cm

        fake_analysis = {"price": 96.5, "rsi": 40.0, "macd": -0.1, "macd_signal": 0.0, "macd_hist": -0.1, "ema20": 98.0, "ema50": 99.0, "ema200": 100.0, "volume_ratio": 0.8, "atr_percent": 1.2}
        fake_result = {"applied": True, "blamed_indicator": "RSI", "explanation": "RSI never confirmed strength.", "confidence": 65}

        with patch.object(main, "_ai_provider_ready", return_value=True), \
             patch("scanner.gather_coin_analysis", return_value=(object(), fake_analysis)), \
             patch.object(main, "analyze_stop_loss", return_value=fake_result) as mock_analyze:
            main._run_sl_postmortem(None, "PMZ-USDT", self._trade())

        mock_analyze.assert_called_once()
        sent_context = mock_analyze.call_args[0][0]
        self.assertEqual(sorted(sent_context["entry_indicators"]), ["EMA Trend", "RSI"])
        self.assertEqual(sent_context["fresh_snapshot"]["rsi"], 40.0)

        profile = cm.load_symbol_profile("PMZ-USDT")
        self.assertEqual(len(profile["sl_postmortems"]), 1)
        self.assertEqual(profile["sl_postmortems"][0]["blamed_indicator"], "RSI")

    def test_ai_not_applied_is_not_recorded(self):
        import main
        import coin_memory as cm

        fake_analysis = {"price": 96.5, "rsi": 40.0}
        with patch.object(main, "_ai_provider_ready", return_value=True), \
             patch("scanner.gather_coin_analysis", return_value=(object(), fake_analysis)), \
             patch.object(main, "analyze_stop_loss", return_value={"applied": False, "reason": "disabled"}):
            main._run_sl_postmortem(None, "PMW-USDT", self._trade())

        profile = cm.load_symbol_profile("PMW-USDT")
        self.assertEqual(len(profile["sl_postmortems"]), 0)


if __name__ == "__main__":
    import unittest
    unittest.main()
