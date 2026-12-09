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


def _seed_pretp1_trade(symbol, side, entry_price, stop_loss, quantity, hours_ago, be_moved=False):
    import trade_manager as tm

    tm.open_trade(
        symbol=symbol, side=side, entry_price=entry_price, quantity=quantity, stop_loss=stop_loss,
        meta={"source": "BOT_RECOMMENDED", "be_moved": be_moved},
    )
    opened_at = (datetime.now(UTC) - timedelta(hours=hours_ago)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    tm.update_trade(symbol, {"opened_at": opened_at})


class ManageDoomStopTests(IsolatedCwdTestCase):
    """2026-08-28: DOOM_STOP_ENABLED defaults to False (see its config.py safety
    note - position management runs unconditionally, even while real trading's
    new-open pause is active), so every test here explicitly patches it True
    except the disabled-by-default check itself."""

    def test_disabled_by_default_does_nothing(self):
        import main

        _seed_pretp1_trade("DFLT-USDT", "LONG", entry_price=100.0, stop_loss=97.0, quantity=1.0, hours_ago=1.0)
        executor = FakeExecutor("DFLT-USDT", "LONG", qty=1.0, market_price=95.0)

        main.manage_doom_stop(executor)  # DOOM_STOP_ENABLED not patched - real default

        self.assertEqual(len(executor.market_closes), 0)

    def test_held_under_min_hold_does_nothing(self):
        import main

        _seed_pretp1_trade("EARLY-USDT", "LONG", entry_price=100.0, stop_loss=97.0, quantity=1.0, hours_ago=0.01)
        executor = FakeExecutor("EARLY-USDT", "LONG", qty=1.0, market_price=95.0)

        with patch.object(main, "DOOM_STOP_ENABLED", True):
            main.manage_doom_stop(executor)

        self.assertEqual(len(executor.market_closes), 0)

    def test_under_loss_threshold_does_nothing(self):
        import main

        _seed_pretp1_trade("SMALL-USDT", "LONG", entry_price=100.0, stop_loss=97.0, quantity=1.0, hours_ago=1.0)
        # only 1% adverse - below DOOM_STOP_LOSS_PCT=2.5
        executor = FakeExecutor("SMALL-USDT", "LONG", qty=1.0, market_price=99.0)

        with patch.object(main, "DOOM_STOP_ENABLED", True):
            main.manage_doom_stop(executor)

        self.assertEqual(len(executor.market_closes), 0)

    def test_past_threshold_but_right_side_of_ema_does_not_fire(self):
        import main

        _seed_pretp1_trade("RIGHTSIDE-USDT", "LONG", entry_price=100.0, stop_loss=93.0, quantity=1.0, hours_ago=1.0)
        executor = FakeExecutor("RIGHTSIDE-USDT", "LONG", qty=1.0, market_price=97.0)  # 3% adverse

        snapshot = {
            "price": 97.0, "atr_raw": 1.0, "rsi": 45.0, "macd_hist": -0.1, "ema20": 96.0,  # price still above ema20
            "volume_ratio": 1.0, "market_regime": "TREND_UP",
        }
        with patch.object(main, "DOOM_STOP_ENABLED", True), \
             patch("scanner.gather_coin_analysis", return_value=(object(), snapshot)):
            main.manage_doom_stop(executor)

        self.assertEqual(len(executor.market_closes), 0)

    def test_past_threshold_and_wrong_side_of_ema_closes_with_doom_stop_reason(self):
        import main
        import trade_manager as tm

        _seed_pretp1_trade("DOOMED-USDT", "LONG", entry_price=100.0, stop_loss=93.0, quantity=1.0, hours_ago=1.0)
        executor = FakeExecutor("DOOMED-USDT", "LONG", qty=1.0, market_price=97.0)  # 3% adverse, past 2.5%

        snapshot = {
            "price": 97.0, "atr_raw": 1.0, "rsi": 38.0, "macd_hist": -0.3, "ema20": 98.0,  # price below ema20
            "volume_ratio": 0.8, "market_regime": "TREND_DOWN",
        }
        with patch.object(main, "DOOM_STOP_ENABLED", True), \
             patch("scanner.gather_coin_analysis", return_value=(object(), snapshot)):
            main.manage_doom_stop(executor)

        self.assertEqual(len(executor.market_closes), 1)
        self.assertIsNone(tm.get_active_trade("DOOMED-USDT"))
        closes = [e for e in tm.load_trade_log() if e.get("event") == "close" and e.get("symbol") == "DOOMED-USDT"]
        self.assertEqual(len(closes), 1)
        self.assertEqual(closes[0]["reason"], "doom_stop")

    def test_short_position_wrong_side_is_price_above_ema(self):
        import main
        import trade_manager as tm

        _seed_pretp1_trade("SDOOM-USDT", "SHORT", entry_price=100.0, stop_loss=107.0, quantity=1.0, hours_ago=1.0)
        executor = FakeExecutor("SDOOM-USDT", "SHORT", qty=1.0, market_price=103.0)  # 3% adverse for SHORT

        snapshot = {
            "price": 103.0, "atr_raw": 1.0, "rsi": 62.0, "macd_hist": 0.3, "ema20": 102.0,  # price above ema20
            "volume_ratio": 0.8, "market_regime": "TREND_UP",
        }
        with patch.object(main, "DOOM_STOP_ENABLED", True), \
             patch("scanner.gather_coin_analysis", return_value=(object(), snapshot)):
            main.manage_doom_stop(executor)

        self.assertEqual(len(executor.market_closes), 1)
        self.assertIsNone(tm.get_active_trade("SDOOM-USDT"))

    def test_ignores_positions_already_past_tp1(self):
        """be_moved=True means manage_runner_exits owns this trade now - nothing
        left to doom-stop protect against, same principle as
        manage_stale_pretp1_positions."""
        import main

        _seed_pretp1_trade(
            "RUNNER-USDT", "LONG", entry_price=100.0, stop_loss=100.0, quantity=1.0, hours_ago=1.0, be_moved=True,
        )
        executor = FakeExecutor("RUNNER-USDT", "LONG", qty=1.0, market_price=90.0)  # deep adverse, doesn't matter

        with patch.object(main, "DOOM_STOP_ENABLED", True):
            main.manage_doom_stop(executor)

        self.assertEqual(len(executor.market_closes), 0)

    def test_no_active_trades_is_a_no_op(self):
        import main

        executor = FakeExecutor("NONE-USDT", "LONG", qty=0.0, market_price=100.0)
        with patch.object(main, "DOOM_STOP_ENABLED", True):
            main.manage_doom_stop(executor)  # must not raise

        self.assertEqual(len(executor.market_closes), 0)


if __name__ == "__main__":
    import unittest

    unittest.main()
