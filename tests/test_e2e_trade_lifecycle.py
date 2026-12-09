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
    """Simulates a BingX account with one open LONG position that can have its TP1 order
    'fill' (quantity reduced) so manage_auto_breakeven has something real to react to."""

    def __init__(self, symbol, side, initial_qty, market_price):
        self.symbol = symbol
        self.side = side
        self.qty = initial_qty
        self.client = FakeClient(market_price)
        self.open_orders = {}  # order_id -> dict
        self._next_order_id = 1
        self.placed_orders = []
        self.canceled_order_ids = []

    def _new_order_id(self):
        oid = str(self._next_order_id)
        self._next_order_id += 1
        return oid

    def get_positions(self, symbol=None):
        if self.qty <= 0:
            return []
        return [{
            "symbol": self.symbol,
            "positionSide": self.side,
            "positionAmt": str(self.qty),
        }]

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

    def fill_tp1(self, filled_qty):
        """Simulate TP1's exchange order executing: order disappears, position shrinks."""
        tp1_order_id = min(
            (oid for oid, o in self.open_orders.items() if o["type"] == "TAKE_PROFIT_TRIGGER"),
            key=lambda oid: self.open_orders[oid]["stopPrice"],
        )
        del self.open_orders[tp1_order_id]
        self.qty = max(self.qty - filled_qty, 0.0)


class TradeLifecycleE2ETests(IsolatedCwdTestCase):
    def test_open_then_tp1_fill_triggers_auto_breakeven(self):
        import main
        import trade_manager

        coin = {
            "symbol": "E2E-USDT",
            "signal": "LONG",
            "entry": 100.0,
            "sl": 97.0,
            "tp1": None, "tp2": None, "tp3": None, "tp4": None,
            "confidence": 65,
            "rr": 3.0,
            "reason": "EMA Trend, Breakout",
        }
        executor = FakeExecutor("E2E-USDT", "LONG", initial_qty=0.0, market_price=100.0)

        with patch.object(main, "BingXAPIError", FakeBingXAPIError), \
             patch.object(main, "send_message", lambda *a, **k: True):
            account_info = {"account_balance": 500.0, "free_margin": 400.0}
            opened = main.execute_open_action(executor, coin, account_info, {})

        self.assertTrue(opened)
        trade = trade_manager.get_active_trade("E2E-USDT")
        self.assertFalse((trade.get("meta") or {}).get("be_moved"))

        # Reflect the real quantity BingX would now report for the open position.
        executor.qty = trade["quantity"]

        # TP1 fills on the exchange - position shrinks by TP1's 75% share.
        tp1_qty = trade["quantity"] * 0.75
        executor.fill_tp1(tp1_qty)

        with patch.object(main, "BingXAPIError", FakeBingXAPIError):
            main.manage_auto_breakeven(executor)

        trade_after = trade_manager.get_active_trade("E2E-USDT")
        meta_after = trade_after.get("meta") or {}
        self.assertTrue(meta_after.get("be_moved"))
        self.assertEqual(meta_after.get("be_move_mode"), "AFTER_TP1")
        # SL should now sit tight against the original entry price (breakeven, "в нуль"),
        # not the original SL - and not the old 0.5%-away fallback either (2026-08-27:
        # BE_STOP_MARKET_BUFFER_PCT=0.05% replaced the old 0.995/1.005 buffer, which gave
        # back a real, visible extra 0.5% whenever market_price had already reached entry).
        self.assertAlmostEqual(trade_after["stop_loss"], 100.0, delta=0.1)

    def test_close_event_updates_coin_memory_and_removes_active_trade(self):
        import main
        import coin_memory as cm
        import trade_manager as tm

        coin = {
            "symbol": "E2E2-USDT",
            "signal": "LONG",
            "entry": 100.0,
            "sl": 97.0,
            "tp1": None, "tp2": None, "tp3": None, "tp4": None,
            "confidence": 65,
            "rr": 3.0,
            "reason": "EMA Trend, Breakout",
        }
        executor = FakeExecutor("E2E2-USDT", "LONG", initial_qty=0.0, market_price=100.0)

        with patch.object(main, "BingXAPIError", FakeBingXAPIError), \
             patch.object(main, "send_message", lambda *a, **k: True):
            account_info = {"account_balance": 500.0, "free_margin": 400.0}
            main.execute_open_action(executor, coin, account_info, {})

        trade = tm.get_active_trade("E2E2-USDT")

        tm.close_trade(
            "E2E2-USDT",
            exit_price=108.0,
            reason="tp3_hit",
            close_meta={},
        )

        self.assertIsNone(tm.get_active_trade("E2E2-USDT"))
        profile = cm.load_symbol_profile("E2E2-USDT")
        self.assertEqual(profile["realized_events"], 1)
        self.assertEqual(profile["wins"], 1)


if __name__ == "__main__":
    import unittest
    unittest.main()
