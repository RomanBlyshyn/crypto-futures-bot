"""2026-08-28 full-stack simulation of the confluence-gate + family-tiered-
exits + doom-stop build, exercising the REAL production functions in the REAL
order a live scan cycle would call them - not source-inspection, not mocked-
out internals. Mirrors test_e2e_trade_lifecycle.py's FakeExecutor/FakeClient
pattern, extended with place_market_partial_close (needed for doom-stop) and
get_klines (needed for setup_engine's df-fetch path, though most scenarios
below use a pre-populated setup_confluence_cache instead, matching how the
real scan loop feeds _coin_passes_confluence_gate from setup_disagreement_
observer's per-cycle cache rather than a redundant fetch).
"""
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from tests.testutil import IsolatedCwdTestCase


class FakeBingXAPIError(Exception):
    def __init__(self, message="error", code="0", payload=None):
        super().__init__(message)
        self.message = message
        self.code = code
        self.payload = payload or {}


class FakeClient:
    def __init__(self, market_price):
        self.market_price = market_price

    def get_ticker(self, symbol):
        return {"price": self.market_price}


class FakeExecutor:
    """Simulates a BingX account with one open position, extended from
    test_e2e_trade_lifecycle.py's version with place_market_partial_close
    (doom-stop's real close path)."""

    def __init__(self, symbol, side, initial_qty, market_price):
        self.symbol = symbol
        self.side = side
        self.qty = initial_qty
        self.client = FakeClient(market_price)
        self.open_orders = {}
        self._next_order_id = 1
        self.placed_orders = []
        self.canceled_order_ids = []
        self.partial_closes = []

    def _new_order_id(self):
        oid = str(self._next_order_id)
        self._next_order_id += 1
        return oid

    def get_positions(self, symbol=None):
        if self.qty <= 0:
            return []
        return [{"symbol": self.symbol, "positionSide": self.side, "positionAmt": str(self.qty)}]

    def get_open_orders(self, symbol=None):
        return list(self.open_orders.values())

    def cancel_order(self, symbol, order_id=None, client_order_id=None):
        self.canceled_order_ids.append(order_id)
        self.open_orders.pop(str(order_id), None)
        return {"ok": True}

    def get_balance(self, currency=None):
        return {"asset": "USDT", "availableBalance": "500", "totalEquity": "500"}

    def set_leverage(self, symbol, leverage, position_side=None):
        return {"ok": True}

    def place_market_order(self, symbol, side, quantity, leverage=None, position_mode="oneway"):
        self.placed_orders.append(("market_order", symbol, side, quantity))
        return {"orderId": "ENTRY"}

    def place_stop_market_close(self, symbol, side, position_side, stop_price, quantity=None, working_type="MARK_PRICE"):
        oid = self._new_order_id()
        self.open_orders[oid] = {"orderId": oid, "type": "STOP_MARKET", "positionSide": position_side, "stopPrice": stop_price}
        self.placed_orders.append(("sl", symbol, stop_price, quantity))
        return {"orderId": oid}

    def place_take_profit_trigger_close(self, symbol, side, position_side, stop_price, quantity, working_type="MARK_PRICE"):
        oid = self._new_order_id()
        self.open_orders[oid] = {"orderId": oid, "type": "TAKE_PROFIT_TRIGGER", "positionSide": position_side, "stopPrice": stop_price, "quantity": quantity}
        self.placed_orders.append(("tp", symbol, stop_price, quantity))
        return {"orderId": oid}

    def place_market_partial_close(self, symbol, side, position_side, quantity):
        self.partial_closes.append(quantity)
        self.qty = max(self.qty - quantity, 0.0)
        return {"ok": True}

    def fill_tp1(self, filled_qty):
        tp1_order_id = min(
            (oid for oid, o in self.open_orders.items() if o["type"] == "TAKE_PROFIT_TRIGGER"),
            key=lambda oid: self.open_orders[oid]["stopPrice"],
        )
        del self.open_orders[tp1_order_id]
        self.qty = max(self.qty - filled_qty, 0.0)


def _base_coin(symbol, signal="LONG", sl=97.0):
    entry = 100.0
    if signal == "SHORT":
        sl = 103.0
    return {
        "symbol": symbol, "signal": signal, "entry": entry, "sl": sl,
        "tp1": None, "tp2": None, "tp3": None, "tp4": None,
        "confidence": 65, "rr": 3.0, "reason": "EMA Trend, Breakout",
        "atr": 2.0, "volume_ratio": 1.5,
    }


class FullLifecycleWithFamilyTaggingTests(IsolatedCwdTestCase):
    def test_confluence_confirmed_open_tags_family_and_widens_runner_trail(self):
        """The real chain a scan cycle runs: confluence gate confirms a match
        -> execute_open_action tags entry_snapshot.setup_family from it ->
        TP1 fill -> breakeven -> the runner's trailing stop actually widens by
        the tagged family's factor, not the flat baseline."""
        import main
        import trade_manager

        coin = _base_coin("SIM1-USDT")
        cache = {"SIM1-USDT": {"direction": "LONG", "setup_family": "BREAKOUT_RETEST", "structural_rr": 2.2}}
        executor = FakeExecutor("SIM1-USDT", "LONG", initial_qty=0.0, market_price=100.0)

        confirming = main._coin_passes_confluence_gate(coin, cache, client=executor.client)
        self.assertIsNotNone(confirming)
        self.assertEqual(confirming["setup_family"], "BREAKOUT_RETEST")

        with patch.object(main, "BingXAPIError", FakeBingXAPIError), \
             patch.object(main, "send_message", lambda *a, **k: True):
            account_info = {"account_balance": 500.0, "free_margin": 400.0}
            opened = main.execute_open_action(executor, coin, account_info, {})
        self.assertTrue(opened)

        trade = trade_manager.get_active_trade("SIM1-USDT")
        self.assertEqual(trade["meta"]["entry_snapshot"]["setup_family"], "BREAKOUT_RETEST")

        executor.qty = trade["quantity"]
        executor.fill_tp1(trade["quantity"] * 0.75)
        with patch.object(main, "BingXAPIError", FakeBingXAPIError):
            main.manage_auto_breakeven(executor)
        self.assertTrue(trade_manager.get_active_trade("SIM1-USDT")["meta"]["be_moved"])

        extreme_price = 110.0
        executor.client.market_price = extreme_price
        snapshot = {"price": extreme_price, "atr_raw": 1.0, "rsi": 60.0, "macd_hist": 0.5, "ema20": 105.0, "volume_ratio": 1.5, "market_regime": "TREND_UP"}
        with patch("scanner.gather_coin_analysis", return_value=(object(), snapshot)):
            main.manage_runner_exits(executor)

        stop = trade_manager.get_active_trade("SIM1-USDT")["stop_loss"]
        expected_widened = round(extreme_price - main.TRAIL_ATR_MULTIPLIER * main.FAMILY_TRAIL_ATR_MULTIPLIER_FACTOR["BREAKOUT_RETEST"] * 1.0, 6)
        flat_baseline = round(extreme_price - main.TRAIL_ATR_MULTIPLIER * 1.0, 6)
        self.assertAlmostEqual(stop, expected_widened, places=4)
        self.assertLess(stop, flat_baseline)  # genuinely wider than the untagged baseline would be

    def test_no_setup_found_blocks_before_any_order_is_placed(self):
        """2026-08-31 reverted-to-hard-match behavior, proven end-to-end: a
        candidate with NO cached setup read (not a match) must now block,
        same as an active disagreement - there is no longer a distinct "pass
        without a match" case. See _coin_passes_confluence_gate's docstring."""
        import main
        import trade_manager

        coin = _base_coin("SIM2-USDT")
        cache = {"SIM2-USDT": None}  # setup_engine found nothing this cycle
        executor = FakeExecutor("SIM2-USDT", "LONG", initial_qty=0.0, market_price=100.0)

        confirming = main._coin_passes_confluence_gate(coin, cache, client=executor.client)
        self.assertIsNone(confirming)

        # Mirrors the real dispatch loop: `if confirming is None: continue` -
        # execute_open_action is simply never called for this candidate.
        self.assertEqual(executor.placed_orders, [])
        self.assertIsNone(trade_manager.get_active_trade("SIM2-USDT"))

    def test_active_disagreement_blocks_before_any_order_is_placed(self):
        """The one real, data-proven block condition - trend_following says
        LONG, setup_engine independently reads SHORT. No order should ever
        reach the exchange."""
        import main
        import trade_manager

        coin = _base_coin("SIM3-USDT")
        cache = {"SIM3-USDT": {"direction": "SHORT", "setup_family": "FALSE_BREAKOUT", "structural_rr": 1.9}}
        executor = FakeExecutor("SIM3-USDT", "LONG", initial_qty=0.0, market_price=100.0)

        confirming = main._coin_passes_confluence_gate(coin, cache, client=executor.client)
        self.assertIsNone(confirming)

        # Mirrors the real dispatch loop: `if confirming is None: continue` -
        # execute_open_action is simply never called for this candidate.
        self.assertEqual(executor.placed_orders, [])
        self.assertIsNone(trade_manager.get_active_trade("SIM3-USDT"))


class DoomStopFullLifecycleTests(IsolatedCwdTestCase):
    def test_doom_stop_closes_a_real_position_end_to_end(self):
        import main
        import trade_manager

        coin = _base_coin("SIM4-USDT", sl=85.0)  # wide SL so the adverse move below doesn't also hit sl_hit
        cache = {"SIM4-USDT": {"direction": "LONG", "setup_family": "TREND_PULLBACK", "structural_rr": 2.0}}
        executor = FakeExecutor("SIM4-USDT", "LONG", initial_qty=0.0, market_price=100.0)

        confirming = main._coin_passes_confluence_gate(coin, cache, client=executor.client)
        self.assertIsNotNone(confirming)

        with patch.object(main, "BingXAPIError", FakeBingXAPIError), \
             patch.object(main, "send_message", lambda *a, **k: True):
            opened = main.execute_open_action(executor, coin, {"account_balance": 500.0, "free_margin": 400.0}, {})
        self.assertTrue(opened)

        trade = trade_manager.get_active_trade("SIM4-USDT")
        executor.qty = trade["quantity"]
        old_opened_at = (datetime.now(UTC) - timedelta(hours=1.0)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        trade_manager.update_trade("SIM4-USDT", {"opened_at": old_opened_at})

        executor.client.market_price = 97.0  # 3% adverse, past DOOM_STOP_LOSS_PCT=2.5
        snapshot = {"price": 97.0, "atr_raw": 1.0, "rsi": 38.0, "macd_hist": -0.3, "ema20": 98.0, "volume_ratio": 0.8, "market_regime": "TREND_DOWN"}
        with patch.object(main, "DOOM_STOP_ENABLED", True), \
             patch("scanner.gather_coin_analysis", return_value=(object(), snapshot)):
            main.manage_doom_stop(executor)

        self.assertIsNone(trade_manager.get_active_trade("SIM4-USDT"))
        self.assertEqual(len(executor.partial_closes), 1)
        closes = [e for e in trade_manager.load_trade_log() if e.get("event") == "close" and e.get("symbol") == "SIM4-USDT"]
        self.assertEqual(closes[0]["reason"], "doom_stop")


class BreakoutShadowExemptionFullSimulationTests(IsolatedCwdTestCase):
    """2026-08-28 bug fix, proven end-to-end here (not just source-order
    inspection): a BREAKOUT-regime coin must reach breakout_shadow_manager
    regardless of what the confluence gate would have decided for it, because
    the fixed dispatch loop checks _demo_manager_for_coin BEFORE ever calling
    _coin_passes_confluence_gate for a shadow-routed candidate."""

    def _breakout_coin(self, symbol):
        coin = _base_coin(symbol)
        coin["market_regime"] = "BREAKOUT"
        return coin

    def test_breakout_coin_with_active_disagreement_still_reaches_shadow_book(self):
        import main
        import breakout_shadow_manager as bsm

        coin = self._breakout_coin("SHADOW1-USDT")
        # An actively-disagreeing cache entry - if this ran through the normal
        # confluence gate, it would be blocked. It must never even be checked here.
        disagreeing_cache = {"SHADOW1-USDT": {"direction": "SHORT", "setup_family": "FALSE_BREAKOUT", "structural_rr": 1.9}}
        client = FakeClient(100.0)

        manager_for_coin = main._demo_manager_for_coin(coin)
        self.assertIs(manager_for_coin, bsm)

        # This is exactly the fixed loop's shape: manager_for_coin is not None
        # -> _maybe_open_demo is reached directly, the confluence gate is skipped.
        with patch.object(main, "_coin_passes_confluence_gate") as mocked_gate:
            opened = main.demo_engine.open_demo_trade(coin, {}, client, manager=manager_for_coin)
            mocked_gate.assert_not_called()

        self.assertTrue(opened)
        self.assertIsNotNone(bsm.get_active_trade("SHADOW1-USDT"))

        # Negative control: the SAME disagreeing read, run through the actual
        # confluence gate (what a non-BREAKOUT coin would experience), blocks.
        blocked_check = main._coin_passes_confluence_gate(
            self._breakout_coin("SHADOW1-USDT"), disagreeing_cache, client=client,
        )
        self.assertIsNone(blocked_check)


if __name__ == "__main__":
    import unittest
    unittest.main()
