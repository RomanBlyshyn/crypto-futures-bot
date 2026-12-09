import os
import time
from unittest.mock import patch

from tests.testutil import IsolatedCwdTestCase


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


def _make_symbols(n):
    return [f"SYM{i}-USDT" for i in range(n)]


class FakeClient:
    def __init__(self, symbols, delay=0.0, candles=None, paused_symbols=None):
        self._symbols = symbols
        self._delay = delay
        self._candles = candles if candles is not None else _make_candles()
        self._paused_symbols = set(paused_symbols or [])
        self.klines_calls = []

    def get_symbols(self):
        return [{"symbol": s} for s in self._symbols]

    def get_klines(self, symbol, timeframe, limit):
        self.klines_calls.append(symbol)
        if symbol in self._paused_symbols:
            from bingx import BingXAPIError
            raise BingXAPIError(109415, f"{symbol} is pause currently,all validted symbols in api")
        if self._delay:
            time.sleep(self._delay)
        return list(self._candles)


class RunLearningBatchTests(IsolatedCwdTestCase):
    def test_learning_batch_populates_coin_memory_current_state_regime(self):
        import coin_memory as cm
        import learning_engine as le
        import market_regime as mr

        client = FakeClient(["REGIME-USDT"])
        le.run_learning_batch(client)

        profile = cm.load_symbol_profile("REGIME-USDT")
        self.assertIn(profile["last_market_regime"], (
            mr.TREND_UP, mr.TREND_DOWN, mr.RANGE, mr.BREAKOUT, mr.HIGH_VOLATILITY, mr.LOW_VOLATILITY,
        ))
        self.assertIsNotNone(profile["last_regime_at"])

    def test_cursor_advances_by_batch_size_each_call(self):
        import learning_engine as le

        client = FakeClient(_make_symbols(300))
        result = le.run_learning_batch(client)

        self.assertEqual(result["processed"], le.LEARNING_BATCH_SIZE)
        state = le.get_state()
        self.assertEqual(state["cursor_index"], le.LEARNING_BATCH_SIZE)

    def test_cursor_wraps_around_after_full_pass(self):
        import learning_engine as le

        client = FakeClient(_make_symbols(7))
        with patch.object(le, "LEARNING_BATCH_SIZE", 3):
            le.run_learning_batch(client)
            le.run_learning_batch(client)
            le.run_learning_batch(client)

        state = le.get_state()
        self.assertEqual(state["cursor_index"], 2)
        self.assertEqual(state["total_passes_completed"], 1)

    def test_time_budget_stops_batch_early(self):
        import learning_engine as le

        client = FakeClient(_make_symbols(50), delay=0.03)
        with patch.object(le, "LEARNING_BATCH_TIME_BUDGET_SECONDS", 0.05):
            result = le.run_learning_batch(client)

        self.assertGreater(result["processed"], 0)
        self.assertLess(result["processed"], 50)

    def test_explicit_batch_size_overrides_the_module_default(self):
        """2026-08-23: main.py passes an explicit larger batch_size during the
        weekend trading-closed window - confirms the override actually takes
        effect instead of the module-level LEARNING_BATCH_SIZE constant."""
        import learning_engine as le

        client = FakeClient(_make_symbols(10))
        result = le.run_learning_batch(client, batch_size=4)

        self.assertEqual(result["processed"], 4)

    def test_explicit_time_budget_overrides_the_module_default(self):
        import learning_engine as le

        client = FakeClient(_make_symbols(50), delay=0.03)
        result = le.run_learning_batch(client, time_budget_seconds=0.05)

        self.assertGreater(result["processed"], 0)
        self.assertLess(result["processed"], 50)

    def test_no_override_still_reads_the_live_module_global(self):
        """Regression guard: batch_size defaulting to None (not a value baked
        in at function-definition time) is what lets the existing
        patch.object(le, "LEARNING_BATCH_SIZE", ...) tests above keep working -
        a naive `batch_size=LEARNING_BATCH_SIZE` default would freeze the value
        at import time and silently ignore any later patch."""
        import learning_engine as le

        client = FakeClient(_make_symbols(10))
        with patch.object(le, "LEARNING_BATCH_SIZE", 4):
            result = le.run_learning_batch(client)

        self.assertEqual(result["processed"], 4)

    def test_never_touches_trade_manager_execution_helpers(self):
        import learning_engine as le

        client = FakeClient(_make_symbols(10))
        with patch("trade_manager.open_trade") as mock_open, \
             patch("trade_manager.close_trade") as mock_close, \
             patch("trade_manager.add_trade") as mock_add:
            le.run_learning_batch(client)

        mock_open.assert_not_called()
        mock_close.assert_not_called()
        mock_add.assert_not_called()

    def test_repeated_wrapped_passes_keep_profile_file_sizes_bounded(self):
        # History lists cap at INDICATOR_HISTORY_MAX (30) - file size legitimately grows
        # while filling that window, so this only proves boundedness *past* the cap
        # (regression guard for the exact 40k-line blowup this bot hit before).
        import coin_memory as cm
        import learning_engine as le

        symbols = _make_symbols(5)
        client = FakeClient(symbols)
        passes_to_fill_cap = cm.INDICATOR_HISTORY_MAX + 5
        with patch.object(le, "LEARNING_BATCH_SIZE", 5):
            for _ in range(passes_to_fill_cap):
                le.run_learning_batch(client)
            size_after_filling_cap = os.path.getsize(cm._symbol_path(symbols[0]))

            for _ in range(10):
                le.run_learning_batch(client)
            size_after_more_passes = os.path.getsize(cm._symbol_path(symbols[0]))

        self.assertLessEqual(size_after_more_passes, size_after_filling_cap + 200)


class PausedSymbolBackoffTests(IsolatedCwdTestCase):
    def test_symbol_reporting_109415_gets_paused_and_skipped_next_batch(self):
        import learning_engine as le

        symbols = _make_symbols(5)
        client = FakeClient(symbols, paused_symbols=["SYM2-USDT"])
        with patch.object(le, "LEARNING_BATCH_SIZE", 5):
            le.run_learning_batch(client)

        state = le.get_state()
        self.assertIn("SYM2-USDT", state["paused_symbols"])

        client.klines_calls.clear()
        with patch.object(le, "LEARNING_BATCH_SIZE", 5):
            le.run_learning_batch(client)

        # Second pass over the same 5-symbol universe must not re-fetch the paused one.
        self.assertNotIn("SYM2-USDT", client.klines_calls)

    def test_paused_symbol_is_retried_again_once_cooldown_expires(self):
        import learning_engine as le

        symbols = _make_symbols(3)
        client = FakeClient(symbols, paused_symbols=["SYM1-USDT"])
        with patch.object(le, "LEARNING_BATCH_SIZE", 3):
            le.run_learning_batch(client)

        state = le.get_state()
        state["paused_symbols"]["SYM1-USDT"] = time.time() - 1  # force-expire
        le._save_state(state)

        client.klines_calls.clear()
        client._paused_symbols.clear()  # exchange re-enabled it
        with patch.object(le, "LEARNING_BATCH_SIZE", 3):
            le.run_learning_batch(client)

        self.assertIn("SYM1-USDT", client.klines_calls)

    def test_non_pause_api_errors_are_not_blocked(self):
        import learning_engine as le
        from bingx import BingXAPIError

        symbols = _make_symbols(3)
        client = FakeClient(symbols)
        original_get_klines = client.get_klines

        def flaky_get_klines(symbol, timeframe, limit):
            if symbol == "SYM1-USDT":
                raise BingXAPIError(80001, "some other transient error")
            return original_get_klines(symbol, timeframe, limit)

        client.get_klines = flaky_get_klines
        with patch.object(le, "LEARNING_BATCH_SIZE", 3):
            le.run_learning_batch(client)

        state = le.get_state()
        self.assertNotIn("SYM1-USDT", state["paused_symbols"])


class StateFileTests(IsolatedCwdTestCase):
    def test_state_persists_across_calls_without_triggering_review_when_not_due(self):
        import ai
        import learning_engine as le

        client = FakeClient(_make_symbols(10))
        # A freshly-initialized state is "just reviewed now" (see _default_state) so a
        # normal small batch shouldn't be due yet - the mock proves no review call fires.
        with patch.object(ai, "get_ai_integration_status") as mock_status:
            le.run_learning_batch(client)
            le.run_learning_batch(client)

        mock_status.assert_not_called()
        state = le.get_state()
        self.assertIsNotNone(state["ai_review"]["last_review_at"])
        self.assertGreater(state["ai_review"]["observations_since_review"], 0)


class BuildLearningReportStrategyPerformanceTests(IsolatedCwdTestCase):
    def test_combines_real_and_demo_by_strategy_breakdowns(self):
        import demo_trade_manager as dtm
        import learning_engine as le
        import trade_manager as tm

        tm.open_trade(symbol="RTF-USDT", side="LONG", entry_price=100.0, quantity=1.0, stop_loss=97.0, meta={"source": "BOT_RECOMMENDED", "strategy": "trend_following"})
        tm.close_trade(symbol="RTF-USDT", exit_price=103.0, reason="tp_hit")

        dtm.open_trade(symbol="DMO-USDT", side="LONG", entry_price=100.0, quantity=1.0, stop_loss=97.0, leverage=25, margin=4.0, meta={"source": "DEMO", "strategy": "momentum"})
        dtm.close_trade(symbol="DMO-USDT", exit_price=95.0, reason="sl_hit")

        state = le._default_state()
        report = le.build_learning_report(state)

        self.assertIn("trend_following", report["strategy_performance"])
        self.assertIn("real", report["strategy_performance"]["trend_following"])
        self.assertIn("momentum", report["strategy_performance"])
        self.assertIn("demo", report["strategy_performance"]["momentum"])


if __name__ == "__main__":
    import unittest
    unittest.main()
