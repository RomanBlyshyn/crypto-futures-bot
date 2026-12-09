from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from tests.testutil import IsolatedCwdTestCase


class FakeClient:
    def __init__(self, market_price):
        self.market_price = market_price

    def get_ticker(self, symbol):
        return {"price": self.market_price}


class FakeExecutor:
    def __init__(self, symbol, side, qty, market_price):
        self.symbol = symbol
        self.side = side
        self.qty = qty
        self.client = FakeClient(market_price)
        self.canceled_order_ids = []
        self.market_closes = []

    def get_positions(self, symbol=None):
        if self.qty <= 0:
            return []
        return [{"symbol": self.symbol, "positionSide": self.side, "positionAmt": str(self.qty)}]

    def get_open_orders(self, symbol=None):
        return []

    def cancel_order(self, symbol, order_id=None, client_order_id=None):
        self.canceled_order_ids.append(order_id)
        return {"ok": True}

    def place_market_partial_close(self, symbol, side, position_side, quantity):
        self.market_closes.append(quantity)
        return {"ok": True}


def _seed_pretp1_trade(symbol, side, entry_price, stop_loss, quantity, hours_ago):
    import trade_manager as tm

    tm.open_trade(
        symbol=symbol, side=side, entry_price=entry_price, quantity=quantity, stop_loss=stop_loss,
        meta={"source": "BOT_RECOMMENDED", "be_moved": False},
    )
    opened_at = (datetime.now(UTC) - timedelta(hours=hours_ago)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    tm.update_trade(symbol, {"opened_at": opened_at})


class ManageStalePretp1PositionsTests(IsolatedCwdTestCase):
    def test_held_under_threshold_does_nothing(self):
        import main
        import trade_manager as tm

        _seed_pretp1_trade("EARLY-USDT", "LONG", entry_price=100.0, stop_loss=97.0, quantity=1.0, hours_ago=2.0)
        executor = FakeExecutor("EARLY-USDT", "LONG", qty=1.0, market_price=100.0)

        main.manage_stale_pretp1_positions(executor)

        self.assertEqual(len(executor.market_closes), 0)
        self.assertIsNotNone(tm.get_active_trade("EARLY-USDT"))

    def test_stale_and_stalled_regime_closes_with_timeout_reason(self):
        import main
        import trade_manager as tm

        _seed_pretp1_trade("STALE-USDT", "LONG", entry_price=100.0, stop_loss=97.0, quantity=1.0, hours_ago=25.0)
        executor = FakeExecutor("STALE-USDT", "LONG", qty=1.0, market_price=100.5)

        range_snapshot = {
            "price": 100.5, "atr_raw": 1.0, "rsi": 50.0, "macd_hist": 0.0, "ema20": 100.4,
            "volume_ratio": 1.0, "market_regime": "RANGE",
        }
        with patch("scanner.gather_coin_analysis", return_value=(object(), range_snapshot)):
            main.manage_stale_pretp1_positions(executor)

        self.assertEqual(len(executor.market_closes), 1)
        self.assertIsNone(tm.get_active_trade("STALE-USDT"))
        closes = [e for e in tm.load_trade_log() if e.get("event") == "close" and e.get("symbol") == "STALE-USDT"]
        self.assertEqual(len(closes), 1)
        self.assertEqual(closes[0]["reason"], "timeout_exit")

    def test_stale_but_still_trending_favorably_does_not_close(self):
        import main
        import trade_manager as tm

        _seed_pretp1_trade("SLOWWIN-USDT", "LONG", entry_price=100.0, stop_loss=97.0, quantity=1.0, hours_ago=10.0)
        executor = FakeExecutor("SLOWWIN-USDT", "LONG", qty=1.0, market_price=101.5)

        trend_up_snapshot = {
            "price": 101.5, "atr_raw": 1.0, "rsi": 58.0, "macd_hist": 0.3, "ema20": 100.8,
            "volume_ratio": 1.4, "market_regime": "TREND_UP",
        }
        with patch("scanner.gather_coin_analysis", return_value=(object(), trend_up_snapshot)):
            main.manage_stale_pretp1_positions(executor)

        self.assertEqual(len(executor.market_closes), 0)
        self.assertIsNotNone(tm.get_active_trade("SLOWWIN-USDT"))

    def test_ignores_positions_already_past_tp1(self):
        """be_moved=True means manage_runner_exits owns this trade now - the stale
        pre-TP1 check must skip it entirely regardless of how long it's been open."""
        import main
        import trade_manager as tm

        tm.open_trade(
            symbol="RUNNER-USDT", side="LONG", entry_price=100.0, quantity=1.0, stop_loss=100.0,
            meta={"source": "BOT_RECOMMENDED", "be_moved": True},
        )
        old_opened_at = (datetime.now(UTC) - timedelta(hours=100.0)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        tm.update_trade("RUNNER-USDT", {"opened_at": old_opened_at})
        executor = FakeExecutor("RUNNER-USDT", "LONG", qty=1.0, market_price=105.0)

        main.manage_stale_pretp1_positions(executor)

        self.assertEqual(len(executor.market_closes), 0)
        self.assertIsNotNone(tm.get_active_trade("RUNNER-USDT"))


if __name__ == "__main__":
    import unittest

    unittest.main()
