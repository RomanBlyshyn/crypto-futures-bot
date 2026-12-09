from unittest.mock import patch

from tests.testutil import IsolatedCwdTestCase


class FakeBingXAPIError(Exception):
    def __init__(self, message="error", code="0", payload=None):
        super().__init__(message)
        self.message = message
        self.code = code
        self.payload = payload or {}


class FakeClient:
    """Stands in for executor.client - only get_ticker is used directly by execute_open_action."""

    def __init__(self, market_price=100.0):
        self.market_price = market_price

    def get_ticker(self, symbol):
        return {"price": self.market_price}


class FakeExecutor:
    def __init__(
        self,
        market_price=100.0,
        sl_should_fail=False,
        sl_fail_forever=True,
        tp_should_fail_keys=(),
        available_balance=500.0,
        total_equity=500.0,
        open_positions_count=0,
    ):
        self.client = FakeClient(market_price)
        self.sl_should_fail = sl_should_fail
        self.sl_fail_forever = sl_fail_forever
        self.tp_should_fail_keys = set(tp_should_fail_keys)
        self.placed_orders = []
        self._sl_attempts = 0
        self.available_balance = available_balance
        self.total_equity = total_equity
        self.open_positions_count = open_positions_count

    def get_positions(self, symbol=None):
        return [{"symbol": f"OTHER{i}-USDT", "positionAmt": "1"} for i in range(self.open_positions_count)]

    def get_balance(self, currency=None):
        return {"asset": "USDT", "availableBalance": str(self.available_balance), "totalEquity": str(self.total_equity)}

    def set_leverage(self, symbol, leverage, position_side=None):
        return {"ok": True}

    def place_market_order(self, symbol, side, quantity, leverage=None, position_mode="oneway"):
        self.placed_orders.append(("market_order", symbol, side, quantity))
        return {"orderId": "ORDER1"}

    def place_stop_market_close(self, symbol, side, position_side, stop_price, quantity=None, working_type="MARK_PRICE"):
        self._sl_attempts += 1
        if self.sl_should_fail and (self.sl_fail_forever or self._sl_attempts == 1):
            raise FakeBingXAPIError("sl rejected", code="99999")
        self.placed_orders.append(("sl", symbol, stop_price, quantity))
        return {"orderId": f"SL{self._sl_attempts}"}

    def place_take_profit_trigger_close(self, symbol, side, position_side, stop_price, quantity, working_type="MARK_PRICE"):
        tp_key = f"tp@{stop_price}"
        for key in self.tp_should_fail_keys:
            if abs(stop_price - key) < 1e-9:
                raise FakeBingXAPIError("tp rejected", code="99999")
        self.placed_orders.append(("tp", symbol, stop_price, quantity))
        return {"orderId": tp_key}


class ExecuteOpenActionTests(IsolatedCwdTestCase):
    def _patch_bingx_error(self, main_module):
        return patch.object(main_module, "BingXAPIError", FakeBingXAPIError)

    def _base_coin(self):
        return {
            "symbol": "TEST-USDT",
            "signal": "LONG",
            "entry": 100.0,
            "sl": 97.0,
            "tp1": None, "tp2": None, "tp3": None, "tp4": None,
            "confidence": 65,
            "rr": 3.0,
            "reason": "EMA Trend, Breakout",
        }

    def test_successful_open_records_real_sl_and_no_missing_flag(self):
        import main
        import trade_manager

        with self._patch_bingx_error(main), patch.object(main, "send_message", lambda *a, **k: True):
            executor = FakeExecutor(market_price=100.0, sl_should_fail=False)
            account_info = {"account_balance": 500.0, "free_margin": 400.0}
            result = main.execute_open_action(executor, self._base_coin(), account_info, {})

        self.assertTrue(result)
        trade = trade_manager.get_active_trade("TEST-USDT")
        self.assertIsNotNone(trade["stop_loss"])
        self.assertFalse((trade.get("meta") or {}).get("sl_missing"))

        sl_orders = [o for o in executor.placed_orders if o[0] == "sl"]
        self.assertEqual(len(sl_orders), 1)

    def test_open_records_entry_snapshot_for_entry_quality_phase1(self):
        """2026-08-08 entry-quality Phase 1: the signal context at open time must
        be captured into meta.entry_snapshot so coin_memory can later correlate it
        with the trade's outcome."""
        import main
        import trade_manager

        coin = self._base_coin()
        coin.update({
            "strategy_id": "trend_following", "market_regime": "TREND_UP", "ema_trend": "BULL",
            "rsi": 55.0, "macd_hist": 0.2, "volume_ratio": 1.4, "atr": 2.1,
            # 2026-08-08 Positive Pattern Learning slice - widened entry_snapshot fields.
            "final_score": 72.5, "confidence": 80, "trust_score": 60,
            "manipulation_risk": 10, "body_to_range": 0.6, "wick_to_range": 0.3,
            "distance_to_ema20_pct": 1.25, "range_position_pct": 45.0,
        })
        with self._patch_bingx_error(main), patch.object(main, "send_message", lambda *a, **k: True):
            executor = FakeExecutor(market_price=100.0)
            result = main.execute_open_action(executor, coin, {"account_balance": 500.0, "free_margin": 400.0}, {})

        self.assertTrue(result)
        snapshot = trade_manager.get_active_trade("TEST-USDT")["meta"]["entry_snapshot"]
        self.assertEqual(snapshot, {
            "strategy_id": "trend_following", "market_regime": "TREND_UP", "ema_trend": "BULL",
            "rsi": 55.0, "macd_hist": 0.2, "volume_ratio": 1.4, "atr_percent": 2.1,
            "final_score": 72.5, "confidence": 80, "trust_score": 60,
            "manipulation_risk": 10, "body_to_range": 0.6, "wick_to_range": 0.3,
            "distance_to_ema20_pct": 1.25, "range_position_pct": 45.0,
            # 2026-08-28: no confluence check ran in this test (coin has no
            # "setup_confirmation" - that's set by main._coin_passes_confluence_gate
            # in the scan loop, not by execute_open_action itself), so both are None.
            "setup_family": None, "structural_rr": None,
        })

    def test_sl_total_failure_journals_missing_sl_and_alerts(self):
        import main
        import trade_manager

        alerts = []
        with self._patch_bingx_error(main), patch.object(main, "send_message", lambda text, **k: alerts.append(text)):
            executor = FakeExecutor(market_price=100.0, sl_should_fail=True, sl_fail_forever=True)
            account_info = {"account_balance": 500.0, "free_margin": 400.0}
            result = main.execute_open_action(executor, self._base_coin(), account_info, {})

        self.assertTrue(result)  # position still opens even if SL placement fails
        trade = trade_manager.get_active_trade("TEST-USDT")
        self.assertIsNone(trade["stop_loss"])
        self.assertTrue((trade.get("meta") or {}).get("sl_missing"))
        self.assertTrue(any("SL" in a for a in alerts))

    def test_tp_targets_use_intended_risk_distance_even_if_sl_placement_failed(self):
        import main
        import trade_manager

        with self._patch_bingx_error(main), patch.object(main, "send_message", lambda *a, **k: True):
            executor = FakeExecutor(market_price=100.0, sl_should_fail=True, sl_fail_forever=True)
            account_info = {"account_balance": 500.0, "free_margin": 400.0}
            main.execute_open_action(executor, self._base_coin(), account_info, {})

        trade = trade_manager.get_active_trade("TEST-USDT")
        # risk = entry(100) - sl(97) = 3%, under MAX_SL_DISTANCE_PCT=3.2 so not
        # clamped; TP1_RR=1.5 -> tp1 = 100 + 3*1.5 = 104.5
        self.assertAlmostEqual(trade["take_profits"]["tp1"], 104.5, delta=0.1)

    def test_tp2_never_gets_a_real_order_only_tp1_does(self):
        import main
        import trade_manager

        with self._patch_bingx_error(main), patch.object(main, "send_message", lambda *a, **k: True):
            executor = FakeExecutor(market_price=100.0, sl_should_fail=False)
            account_info = {"account_balance": 500.0, "free_margin": 400.0}
            main.execute_open_action(executor, self._base_coin(), account_info, {})

        tp_orders = [o for o in executor.placed_orders if o[0] == "tp"]
        self.assertEqual(len(tp_orders), 1)

        trade = trade_manager.get_active_trade("TEST-USDT")
        meta = trade.get("meta") or {}
        runner = meta.get("runner") or {}
        self.assertAlmostEqual(runner.get("qty_initial"), trade["quantity"] * 0.25, delta=0.05)
        self.assertIsNotNone(runner.get("price_anchor"))
        self.assertFalse((runner.get("trailing") or {}).get("active"))

    def test_position_size_split_is_75_25(self):
        import main

        with self._patch_bingx_error(main), patch.object(main, "send_message", lambda *a, **k: True):
            executor = FakeExecutor(market_price=100.0)
            account_info = {"account_balance": 500.0, "free_margin": 400.0}
            main.execute_open_action(executor, self._base_coin(), account_info, {})

        tp_orders = [o for o in executor.placed_orders if o[0] == "tp"]
        self.assertEqual(len(tp_orders), 1)

        import trade_manager
        trade = trade_manager.get_active_trade("TEST-USDT")
        tp1_qty = tp_orders[0][3]
        self.assertAlmostEqual(tp1_qty / trade["quantity"], 0.75, delta=0.02)

    def test_ai_provider_not_ready_no_longer_blocks_real_open(self):
        """ТЗ (2026-08-07): AI is a consultant everywhere now, not a gate anywhere -
        including at the real-order-placement step (the old AI_STRICT_PROVIDER_ONLY
        fail-closed check). A down/unready AI provider must not stop a manually-clicked
        real open, same principle already applied to the pre-send/demo path."""
        import main

        with self._patch_bingx_error(main), \
             patch.object(main, "send_message", lambda *a, **k: True), \
             patch.object(main, "_ai_provider_ready", return_value=False):
            executor = FakeExecutor(market_price=100.0, sl_should_fail=False)
            account_info = {"account_balance": 500.0, "free_margin": 400.0}
            result = main.execute_open_action(executor, self._base_coin(), account_info, {})

        self.assertTrue(result)
        self.assertTrue(any(o[0] == "market_order" for o in executor.placed_orders))

    def test_margin_tight_guard_uses_final_score_not_confidence(self):
        """2026-08-07: this guard used to key off raw confidence (>=62) - now keyed
        off FinalScore, since confidence must stay strategy-internal and only
        FinalScore may gate a cross-module decision."""
        import main

        coin = self._base_coin()
        coin["confidence"] = 95  # would have bypassed under the old raw-confidence check
        coin["final_score"] = 50  # but FinalScore is unremarkable
        with self._patch_bingx_error(main), patch.object(main, "send_message", lambda *a, **k: True):
            executor = FakeExecutor(market_price=100.0, available_balance=20.0, total_equity=100.0)
            result = main.execute_open_action(executor, coin, {"account_balance": 100.0, "free_margin": 20.0}, {})
        self.assertFalse(result)

        coin["final_score"] = 95  # standout FinalScore this time
        with self._patch_bingx_error(main), patch.object(main, "send_message", lambda *a, **k: True):
            executor = FakeExecutor(market_price=100.0, available_balance=20.0, total_equity=100.0)
            result = main.execute_open_action(executor, coin, {"account_balance": 100.0, "free_margin": 20.0}, {})
        self.assertTrue(result)

    def test_too_many_positions_guard_uses_final_score_not_confidence(self):
        """2026-08-07: same fix as the margin-tight guard above."""
        import main

        coin = self._base_coin()
        coin["final_score"] = 50
        with self._patch_bingx_error(main), patch.object(main, "send_message", lambda *a, **k: True):
            executor = FakeExecutor(market_price=100.0, open_positions_count=30)
            result = main.execute_open_action(executor, coin, {"account_balance": 500.0, "free_margin": 400.0}, {})
        self.assertFalse(result)

        coin["final_score"] = 95
        with self._patch_bingx_error(main), patch.object(main, "send_message", lambda *a, **k: True):
            executor = FakeExecutor(market_price=100.0, open_positions_count=30)
            result = main.execute_open_action(executor, coin, {"account_balance": 500.0, "free_margin": 400.0}, {})
        self.assertTrue(result)

    def test_hard_position_cap_blocks_at_real_max_open_positions(self):
        """2026-08-21: REAL_MAX_OPEN_POSITIONS is a hard, unconditional ceiling
        (unlike the score/RR-bypassable soft gate at 30 tested above) - mirrors
        demo_engine's DEMO_MAX_OPEN_POSITIONS cap, needed now that autonomous
        real trading has no manual checkpoint to catch runaway concurrency."""
        import main
        from config import REAL_MAX_OPEN_POSITIONS

        coin = self._base_coin()
        coin["final_score"] = 99  # even a standout score must not bypass this
        with self._patch_bingx_error(main), patch.object(main, "send_message", lambda *a, **k: True):
            executor = FakeExecutor(market_price=100.0, open_positions_count=REAL_MAX_OPEN_POSITIONS)
            result = main.execute_open_action(executor, coin, {"account_balance": 500.0, "free_margin": 400.0}, {})
        self.assertFalse(result)

    def test_hard_position_cap_does_not_block_just_under_the_limit(self):
        import main
        from config import REAL_MAX_OPEN_POSITIONS

        coin = self._base_coin()
        coin["final_score"] = 99  # clears the pre-existing soft quality gate at open_count>=30
        with self._patch_bingx_error(main), patch.object(main, "send_message", lambda *a, **k: True):
            executor = FakeExecutor(market_price=100.0, open_positions_count=REAL_MAX_OPEN_POSITIONS - 1)
            result = main.execute_open_action(executor, coin, {"account_balance": 500.0, "free_margin": 400.0}, {})
        self.assertTrue(result)


class RealLeverageSizingParityTests(IsolatedCwdTestCase):
    """2026-08-21: execute_open_action used to always size leverage off a flat
    DEFAULT_LEVERAGE=25 regardless of the symbol's real stop distance - now
    derives it from risk_sizing.recommended_leverage, the same formula
    demo_engine.open_demo_trade already validated (see that module's own
    2026-08-16 STABLE-USDT bugfix comment for why this matters: an ATR-only
    estimate diverging from the real placed stop blew a stop-out's actual
    risk past the intended target). This is the real-money counterpart to
    tests/test_integration_demo_engine.py's
    test_volatile_coin_gets_lower_computed_leverage_than_calm_coin."""

    def _patch_bingx_error(self, main_module):
        return patch.object(main_module, "BingXAPIError", FakeBingXAPIError)

    def _coin(self, sl, final_score):
        return {
            "symbol": "TEST-USDT",
            "signal": "LONG",
            "entry": 100.0,
            "sl": sl,
            "tp1": None, "tp2": None, "tp3": None, "tp4": None,
            "confidence": 65,
            "rr": 3.0,
            "reason": "EMA Trend, Breakout",
            "final_score": final_score,
        }

    def test_leverage_derived_from_real_stop_distance_and_final_score(self):
        import main
        import risk_sizing
        import trade_manager
        from config import DEFAULT_LEVERAGE, FINAL_SCORE_TIER1, FINAL_SCORE_TIER2, FINAL_SCORE_TIER3

        coin = self._coin(sl=96.8, final_score=90.0)  # natural_stop_pct = 3.2%
        with self._patch_bingx_error(main), patch.object(main, "send_message", lambda *a, **k: True):
            executor = FakeExecutor(market_price=100.0)
            result = main.execute_open_action(executor, coin, {"account_balance": 500.0, "free_margin": 400.0}, {})

        self.assertTrue(result)
        trade = trade_manager.get_active_trade("TEST-USDT")

        natural_stop_pct = risk_sizing.natural_sl_distance_pct(100.0, 96.8)
        target_risk_pct = risk_sizing.target_margin_risk_pct(90.0, FINAL_SCORE_TIER1, FINAL_SCORE_TIER2, FINAL_SCORE_TIER3)
        expected_leverage = int(risk_sizing.recommended_leverage(natural_stop_pct, target_risk_pct, DEFAULT_LEVERAGE))

        self.assertEqual(trade["leverage"], expected_leverage)
        self.assertNotEqual(trade["leverage"], DEFAULT_LEVERAGE)

    def test_tighter_stop_earns_higher_leverage_than_wider_stop(self):
        """Same target risk%, different stop width - the tighter stop must earn
        more leverage (risk_sizing's whole point: hold margin-risk% roughly
        constant across symbols regardless of how wide their stop needs to be)."""
        import main
        import trade_manager

        tight = self._coin(sl=99.0, final_score=85.0)  # 1% stop
        with self._patch_bingx_error(main), patch.object(main, "send_message", lambda *a, **k: True):
            main.execute_open_action(FakeExecutor(market_price=100.0), tight, {"account_balance": 500.0, "free_margin": 400.0}, {})
        tight_leverage = trade_manager.get_active_trade("TEST-USDT")["leverage"]
        trade_manager.remove_active_trade("TEST-USDT")

        wide = self._coin(sl=95.0, final_score=85.0)  # 5% stop
        with self._patch_bingx_error(main), patch.object(main, "send_message", lambda *a, **k: True):
            main.execute_open_action(FakeExecutor(market_price=100.0), wide, {"account_balance": 500.0, "free_margin": 400.0}, {})
        wide_leverage = trade_manager.get_active_trade("TEST-USDT")["leverage"]

        self.assertGreater(tight_leverage, wide_leverage)

    def test_falls_back_to_flat_default_when_final_score_missing(self):
        """Regression guard: a coin with no final_score (shouldn't happen for a
        real scored signal, but demo_engine has the same fallback branch for
        exactly this reason) must still open, using the old flat leverage."""
        import main
        import trade_manager
        from config import DEFAULT_LEVERAGE

        coin = self._coin(sl=96.8, final_score=None)
        with self._patch_bingx_error(main), patch.object(main, "send_message", lambda *a, **k: True):
            executor = FakeExecutor(market_price=100.0)
            result = main.execute_open_action(executor, coin, {"account_balance": 500.0, "free_margin": 400.0}, {})

        self.assertTrue(result)
        trade = trade_manager.get_active_trade("TEST-USDT")
        self.assertEqual(trade["leverage"], DEFAULT_LEVERAGE)

    def test_notional_no_longer_clipped_by_the_old_position_notional_target(self):
        """2026-08-21: POSITION_NOTIONAL_TARGET_USD (100.0) used to cap notional
        regardless of leverage - removed for parity with demo_engine (which has
        no such cap). A balance/leverage combination that would have been
        clipped under the old cap must now size the full uncapped notional."""
        import main
        import trade_manager
        from config import POSITION_SIZE_PERCENT

        # balance=2000, 1% margin=20; at even a modest leverage this notional
        # (>=100) would have been clipped to exactly 100.0 under the old cap.
        coin = self._coin(sl=96.8, final_score=90.0)
        with self._patch_bingx_error(main), patch.object(main, "send_message", lambda *a, **k: True):
            # Sizing now uses the freshly-refetched balance (executor.get_balance),
            # not the cycle-start snapshot - keep both in sync in this test.
            executor = FakeExecutor(market_price=100.0, available_balance=1600.0, total_equity=2000.0)
            main.execute_open_action(executor, coin, {"account_balance": 2000.0, "free_margin": 1600.0}, {})

        trade = trade_manager.get_active_trade("TEST-USDT")
        margin_amount = 2000.0 * (POSITION_SIZE_PERCENT / 100.0)
        expected_notional = margin_amount * trade["leverage"]
        actual_notional = trade["quantity"] * trade["entry_price"]

        self.assertGreater(expected_notional, 100.0)  # sanity: this case would have been clipped
        self.assertAlmostEqual(actual_notional, expected_notional, delta=1.0)


class CostAwarenessGateTests(IsolatedCwdTestCase):
    """2026-08-08: a real open must be skipped if its TP1 target can't clear
    round-trip costs by MIN_EXPECTED_NET_PROFIT_USDT."""

    def _patch_bingx_error(self, main_module):
        return patch.object(main_module, "BingXAPIError", FakeBingXAPIError)

    def _base_coin(self):
        return {
            "symbol": "TEST-USDT",
            "signal": "LONG",
            "entry": 100.0,
            "sl": 97.0,
            "tp1": None, "tp2": None, "tp3": None, "tp4": None,
            "confidence": 65,
            "rr": 3.0,
            "reason": "EMA Trend, Breakout",
        }

    def test_razor_thin_tp1_target_is_skipped(self):
        import main

        coin = self._base_coin()
        coin["tp1"] = 100.05  # a few cents above entry - can't clear fees on ~$100 notional
        with self._patch_bingx_error(main), patch.object(main, "send_message", lambda *a, **k: True):
            executor = FakeExecutor(market_price=100.0)
            result = main.execute_open_action(executor, coin, {"account_balance": 500.0, "free_margin": 400.0}, {})

        self.assertFalse(result)
        self.assertEqual(executor.placed_orders, [])

    def test_normal_tp1_target_still_opens(self):
        import main

        coin = self._base_coin()
        coin["tp1"] = 106.5  # a normal RR-shaped target - comfortably clears costs
        with self._patch_bingx_error(main), patch.object(main, "send_message", lambda *a, **k: True):
            executor = FakeExecutor(market_price=100.0)
            result = main.execute_open_action(executor, coin, {"account_balance": 500.0, "free_margin": 400.0}, {})

        self.assertTrue(result)


class StaleEntryRRConsistencyTests(IsolatedCwdTestCase):
    """2026-08-13: forensic pass over 56 demo trades stopped out before TP1 found
    real cases with RR to TP1 as low as 0.10 despite TP1_RR (then 1.3, now 1.5) - traced to
    entry/SL/TP anchoring to two different prices whenever the scan-time signal
    price and the live ticker price at open time diverged by under the 3%
    stale-entry tolerance (routine in a fast market, not an edge case). SL/TP
    always anchored to market_price; the journaled entry silently kept the older
    scan price. Fixed by always preferring market_price for entry too, so all
    three anchor to the same number."""

    def _patch_bingx_error(self, main_module):
        return patch.object(main_module, "BingXAPIError", FakeBingXAPIError)

    def test_short_entry_recorded_matches_market_price_not_stale_scan_price(self):
        import main
        import trade_manager

        # Scan-time signal price (100) has drifted from the live ticker (102) by
        # ~2% - adverse for this SHORT, but still under the 3% stale-entry cutoff
        # that used to be the only trigger for correcting execution_entry_price.
        coin = {
            "symbol": "TEST-USDT",
            "signal": "SHORT",
            "entry": 100.0,
            "sl": 103.0,
            "tp1": None, "tp2": None, "tp3": None, "tp4": None,
            "confidence": 65,
            "rr": 3.0,
            "reason": "EMA Trend, Breakdown",
        }
        with self._patch_bingx_error(main), patch.object(main, "send_message", lambda *a, **k: True):
            executor = FakeExecutor(market_price=102.0, sl_should_fail=False)
            account_info = {"account_balance": 500.0, "free_margin": 400.0}
            result = main.execute_open_action(executor, coin, account_info, {})

        self.assertTrue(result)
        trade = trade_manager.get_active_trade("TEST-USDT")
        # Entry must be recorded at the live price (102), not the stale scan
        # price (100) - otherwise SL/TP (anchored to 102 for exchange-order
        # validity) and the journaled entry (100) measure risk/reward off two
        # different prices.
        self.assertAlmostEqual(trade["entry_price"], 102.0, delta=0.01)

        risk = abs(trade["entry_price"] - trade["stop_loss"])
        reward = abs(trade["take_profits"]["tp1"] - trade["entry_price"])
        self.assertAlmostEqual(reward / risk, 1.5, delta=0.02)  # TP1_RR, restored


class SymbolSlCooldownGuardTests(IsolatedCwdTestCase):
    """2026-08-13: execute_open_action must refuse to reopen a symbol that just
    stopped out - see main.symbol_in_sl_cooldown."""

    def _patch_bingx_error(self, main_module):
        return patch.object(main_module, "BingXAPIError", FakeBingXAPIError)

    def _base_coin(self):
        return {
            "symbol": "TEST-USDT",
            "signal": "LONG",
            "entry": 100.0,
            "sl": 97.0,
            "tp1": None, "tp2": None, "tp3": None, "tp4": None,
            "confidence": 65,
            "rr": 3.0,
            "reason": "EMA Trend, Breakout",
        }

    def test_blocks_reopen_within_cooldown(self):
        import main
        import trade_manager
        from datetime import UTC, datetime

        recent_close_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        trade_manager.append_trade_log({
            "event": "close", "symbol": "TEST-USDT", "reason": "sl_hit",
            "timestamp": recent_close_iso,
        })

        with self._patch_bingx_error(main), patch.object(main, "send_message", lambda *a, **k: True):
            executor = FakeExecutor(market_price=100.0)
            result = main.execute_open_action(executor, self._base_coin(), {"account_balance": 500.0, "free_margin": 400.0}, {})

        self.assertFalse(result)
        self.assertEqual(executor.placed_orders, [])

    def test_allows_open_when_no_recent_sl(self):
        import main

        with self._patch_bingx_error(main), patch.object(main, "send_message", lambda *a, **k: True):
            executor = FakeExecutor(market_price=100.0)
            result = main.execute_open_action(executor, self._base_coin(), {"account_balance": 500.0, "free_margin": 400.0}, {})

        self.assertTrue(result)


class ExecuteOpenActionSetupDisagreementLateGateTests(IsolatedCwdTestCase):
    """2026-08-25: retrospective audit (replayed Setup Engine against all 167
    real trades on real historical klines at the exact entry instant) found
    6/6 real LONG opens where Setup Engine independently read the OPPOSITE
    direction - and all 6 lost - despite the earlier DISAGREE check in
    _maybe_dispatch_real having already passed every one of them. Root cause:
    that check runs against a ticker price fetched BEFORE this function's own
    get_positions()/get_balance() calls, while execution_entry_price here
    comes from a SEPARATE, later get_ticker() call - during a fast move
    (exactly what a false-breakout setup is) the gap is enough for the
    structural read to flip after the earlier check already passed. This is
    the authoritative final gate, checked against the exact price the order
    is about to use - mirrors demo_engine.open_demo_trade's own pattern,
    which never had this gap (checks against the same execution_entry_price
    it just computed, no calls in between)."""

    def _base_coin(self):
        return {
            "symbol": "TEST-USDT",
            "signal": "LONG",
            "entry": 100.0,
            "sl": 97.0,
            "tp1": None, "tp2": None, "tp3": None, "tp4": None,
            "confidence": 65,
            "rr": 3.0,
            "reason": "EMA Trend, Breakout",
            "atr": 2.0,
            "volume_ratio": 1.2,
        }

    def _patch_bingx_error(self, main_module):
        return patch.object(main_module, "BingXAPIError", FakeBingXAPIError)

    def test_blocks_open_when_setup_engine_disagrees_at_execution_price(self):
        import main

        with self._patch_bingx_error(main), \
             patch.object(main, "SETUP_DISAGREEMENT_GATE_ENABLED", True), \
             patch.object(main.demo_engine, "_setup_engine_disagrees", return_value=True), \
             patch.object(main, "send_message", lambda *a, **k: True):
            executor = FakeExecutor(market_price=100.0)
            result = main.execute_open_action(executor, self._base_coin(), {"account_balance": 500.0, "free_margin": 400.0}, {})

        self.assertFalse(result)
        self.assertEqual(executor.placed_orders, [])

    def test_checks_against_the_actual_execution_price_not_the_stale_scan_price(self):
        """coin['entry'] (stale scan price) is 100.0 but the fresh ticker
        (execution_entry_price) is 108.0 - the disagree check must receive
        108.0, the exact number the order actually gets sized/placed
        against, not the older scan-time estimate."""
        import main

        captured = {}

        def fake_disagrees(symbol, client, position_side, entry_price, atr_percent, volume_ratio):
            captured["entry_price"] = entry_price
            captured["position_side"] = position_side
            return False

        with self._patch_bingx_error(main), \
             patch.object(main, "SETUP_DISAGREEMENT_GATE_ENABLED", True), \
             patch.object(main.demo_engine, "_setup_engine_disagrees", side_effect=fake_disagrees), \
             patch.object(main, "send_message", lambda *a, **k: True):
            executor = FakeExecutor(market_price=108.0)
            result = main.execute_open_action(executor, self._base_coin(), {"account_balance": 500.0, "free_margin": 400.0}, {})

        self.assertTrue(result)
        self.assertAlmostEqual(captured["entry_price"], 108.0)
        self.assertEqual(captured["position_side"], "LONG")

    def test_open_proceeds_normally_when_setup_engine_does_not_disagree(self):
        import main

        with self._patch_bingx_error(main), \
             patch.object(main, "SETUP_DISAGREEMENT_GATE_ENABLED", True), \
             patch.object(main.demo_engine, "_setup_engine_disagrees", return_value=False), \
             patch.object(main, "send_message", lambda *a, **k: True):
            executor = FakeExecutor(market_price=100.0)
            result = main.execute_open_action(executor, self._base_coin(), {"account_balance": 500.0, "free_margin": 400.0}, {})

        self.assertTrue(result)
        self.assertTrue(any(o[0] == "market_order" for o in executor.placed_orders))

    def test_gate_disabled_flag_skips_the_check_entirely(self):
        import main

        with self._patch_bingx_error(main), \
             patch.object(main, "SETUP_DISAGREEMENT_GATE_ENABLED", False), \
             patch.object(main.demo_engine, "_setup_engine_disagrees") as mock_disagrees, \
             patch.object(main, "send_message", lambda *a, **k: True):
            executor = FakeExecutor(market_price=100.0)
            result = main.execute_open_action(executor, self._base_coin(), {"account_balance": 500.0, "free_margin": 400.0}, {})

        self.assertTrue(result)
        mock_disagrees.assert_not_called()


if __name__ == "__main__":
    import unittest
    unittest.main()
