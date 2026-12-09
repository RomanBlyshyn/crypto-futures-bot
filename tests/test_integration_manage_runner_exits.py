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
        self.stop_orders_placed = []

    def get_positions(self, symbol=None):
        if self.qty <= 0:
            return []
        return [{"symbol": self.symbol, "positionSide": self.side, "positionAmt": str(self.qty)}]

    def get_open_orders(self, symbol=None):
        return []

    def cancel_order(self, symbol, order_id=None, client_order_id=None):
        self.canceled_order_ids.append(order_id)
        return {"ok": True}

    def place_stop_market_close(self, symbol, side, position_side, stop_price, quantity=None, working_type="MARK_PRICE"):
        self.stop_orders_placed.append(stop_price)
        return {"orderId": f"SL-{len(self.stop_orders_placed)}"}

    def place_market_partial_close(self, symbol, side, position_side, quantity):
        self.market_closes.append(quantity)
        return {"ok": True}


def _seed_runner_trade(symbol, side, entry_price, stop_loss, quantity):
    import trade_manager as tm

    tm.open_trade(
        symbol=symbol, side=side, entry_price=entry_price, quantity=quantity, stop_loss=stop_loss,
        meta={
            "source": "BOT_RECOMMENDED",
            "be_moved": True,
            "runner": {
                "qty_initial": quantity,
                "price_anchor": entry_price * 1.02,
                "trailing": {"active": False, "extreme_price": None, "stop_price": None, "last_update_at": 0.0},
                "momentum": {"last_check_at": 0.0, "snapshot": None},
            },
        },
    )


class ManageRunnerExitsTests(IsolatedCwdTestCase):
    def test_trailing_stop_already_filled_closes_with_specific_reason(self):
        import main
        import trade_manager as tm

        _seed_runner_trade("RUN-USDT", "LONG", entry_price=100.0, stop_loss=100.0, quantity=1.0)
        # Exchange reports zero remaining quantity - the trailing SL order already filled.
        executor = FakeExecutor("RUN-USDT", "LONG", qty=0.0, market_price=105.0)

        main.manage_runner_exits(executor)

        self.assertIsNone(tm.get_active_trade("RUN-USDT"))
        closes = [e for e in tm.load_trade_log() if e.get("event") == "close" and e.get("symbol") == "RUN-USDT"]
        self.assertEqual(len(closes), 1)
        self.assertEqual(closes[0]["reason"], "trailing_stop_hit")

    def test_single_momentum_loss_reading_does_not_close_yet(self):
        """2026-08-11 RR-asymmetry hot-fix: a lone bad reading right after TP1 is
        exactly the single-candle noise this confirmation counter exists to
        filter out - see MOMENTUM_EXIT_CONFIRM_STRIKES's config.py comment."""
        import main
        import trade_manager as tm

        _seed_runner_trade("RUN2-USDT", "LONG", entry_price=100.0, stop_loss=100.0, quantity=1.0)
        executor = FakeExecutor("RUN2-USDT", "LONG", qty=1.0, market_price=105.0)

        bad_snapshot = {"price": 105.0, "atr_raw": 1.0, "rsi": 40.0, "macd_hist": -0.2, "ema20": 104.0, "volume_ratio": 1.0}
        with patch("scanner.gather_coin_analysis", return_value=(object(), bad_snapshot)):
            main.manage_runner_exits(executor)

        self.assertEqual(len(executor.market_closes), 0)
        trade = tm.get_active_trade("RUN2-USDT")
        self.assertIsNotNone(trade)
        self.assertEqual(trade["meta"]["runner"]["momentum_strikes"], 1)

    def test_two_consecutive_fresh_momentum_loss_readings_confirm_the_close(self):
        import main
        import trade_manager as tm
        from config import MOMENTUM_EXIT_CONFIRM_STRIKES

        self.assertEqual(MOMENTUM_EXIT_CONFIRM_STRIKES, 2)  # this test's shape assumes exactly 2

        _seed_runner_trade("RUN2B-USDT", "LONG", entry_price=100.0, stop_loss=100.0, quantity=1.0)
        executor = FakeExecutor("RUN2B-USDT", "LONG", qty=1.0, market_price=105.0)
        bad_snapshot = {"price": 105.0, "atr_raw": 1.0, "rsi": 40.0, "macd_hist": -0.2, "ema20": 104.0, "volume_ratio": 1.0}

        with patch("scanner.gather_coin_analysis", return_value=(object(), bad_snapshot)):
            main.manage_runner_exits(executor)  # strike 1, no close

        # Simulate the throttle window elapsing so the next call fetches a fresh
        # (not cached) snapshot - the confirmation counter only advances on
        # genuinely new data, not repeated reads of the same fetch.
        trade = tm.get_active_trade("RUN2B-USDT")
        trade["meta"]["runner"]["momentum"]["last_check_at"] = 0.0
        tm.update_trade("RUN2B-USDT", {"meta": trade["meta"]})

        with patch("scanner.gather_coin_analysis", return_value=(object(), bad_snapshot)):
            main.manage_runner_exits(executor)  # strike 2, confirmed -> close

        self.assertEqual(len(executor.market_closes), 1)
        self.assertIsNone(tm.get_active_trade("RUN2B-USDT"))
        closes = [e for e in tm.load_trade_log() if e.get("event") == "close" and e.get("symbol") == "RUN2B-USDT"]
        self.assertEqual(len(closes), 1)
        self.assertTrue(closes[0]["reason"].startswith("momentum_exit"))

    def test_implausible_ticker_price_triggers_throttled_telegram_alert(self):
        """2026-08-20: a ticker outside the sanity-check tolerance freezes runner
        management entirely (real bad tick or real large move, indistinguishable) -
        the user asked for an hourly Telegram nudge per stuck position instead of
        silently sitting on it. Wiring check: manage_runner_exits must call the
        alert helper (unit-tested on its own in test_unit_runner_management.py)
        when the ticker is rejected."""
        import main
        import trade_manager as tm

        _seed_runner_trade("RUN4-USDT", "LONG", entry_price=100.0, stop_loss=100.0, quantity=1.0)
        # +100% from entry - far past the tolerance floor regardless of ATR/hold-time.
        executor = FakeExecutor("RUN4-USDT", "LONG", qty=1.0, market_price=200.0)

        with patch("main.send_message", return_value=True) as mock_send:
            main.manage_runner_exits(executor)

        mock_send.assert_called_once()
        self.assertIn("RUN4-USDT", mock_send.call_args[0][0])
        self.assertNotIn("демо", mock_send.call_args[0][0])

        trade = tm.get_active_trade("RUN4-USDT")
        self.assertIsNotNone(trade["meta"].get("implausible_price_alert_at"))

    def test_momentum_clearing_between_reads_resets_the_strike_counter(self):
        import main
        import trade_manager as tm

        _seed_runner_trade("RUN2C-USDT", "LONG", entry_price=100.0, stop_loss=100.0, quantity=1.0)
        executor = FakeExecutor("RUN2C-USDT", "LONG", qty=1.0, market_price=105.0)
        bad_snapshot = {"price": 105.0, "atr_raw": 1.0, "rsi": 40.0, "macd_hist": -0.2, "ema20": 104.0, "volume_ratio": 1.0}
        good_snapshot = {"price": 110.0, "atr_raw": 1.0, "rsi": 60.0, "macd_hist": 0.5, "ema20": 106.0, "volume_ratio": 1.5}

        with patch("scanner.gather_coin_analysis", return_value=(object(), bad_snapshot)):
            main.manage_runner_exits(executor)  # strike 1

        trade = tm.get_active_trade("RUN2C-USDT")
        trade["meta"]["runner"]["momentum"]["last_check_at"] = 0.0
        tm.update_trade("RUN2C-USDT", {"meta": trade["meta"]})

        with patch("scanner.gather_coin_analysis", return_value=(object(), good_snapshot)):
            main.manage_runner_exits(executor)  # momentum healthy again -> resets

        trade = tm.get_active_trade("RUN2C-USDT")
        self.assertIsNotNone(trade)
        self.assertEqual(trade["meta"]["runner"]["momentum_strikes"], 0)

    def test_healthy_momentum_ratchets_trailing_stop_up(self):
        import main
        import trade_manager as tm

        _seed_runner_trade("RUN3-USDT", "LONG", entry_price=100.0, stop_loss=100.0, quantity=1.0)
        executor = FakeExecutor("RUN3-USDT", "LONG", qty=1.0, market_price=110.0)

        good_snapshot = {"price": 110.0, "atr_raw": 1.0, "rsi": 60.0, "macd_hist": 0.5, "ema20": 106.0, "volume_ratio": 1.5}
        with patch("scanner.gather_coin_analysis", return_value=(object(), good_snapshot)):
            main.manage_runner_exits(executor)

        # candidate = 110 - 1.8*1.0 = 108.2, well above the breakeven stop of 100 -> replaces.
        self.assertEqual(len(executor.stop_orders_placed), 1)
        self.assertAlmostEqual(executor.stop_orders_placed[0], 108.2, places=1)

        trade = tm.get_active_trade("RUN3-USDT")
        self.assertAlmostEqual(trade["stop_loss"], 108.2, places=1)
        self.assertTrue(trade["meta"]["runner"]["trailing"]["active"])

    def test_trail_never_loosens_on_a_pullback(self):
        import main
        import trade_manager as tm

        _seed_runner_trade("RUN4-USDT", "LONG", entry_price=100.0, stop_loss=100.0, quantity=1.0)

        # First tick: price runs to 110, stop should ratchet up to 108.2.
        executor1 = FakeExecutor("RUN4-USDT", "LONG", qty=1.0, market_price=110.0)
        good_snapshot = {"price": 110.0, "atr_raw": 1.0, "rsi": 60.0, "macd_hist": 0.5, "ema20": 106.0, "volume_ratio": 1.5}
        with patch("scanner.gather_coin_analysis", return_value=(object(), good_snapshot)):
            main.manage_runner_exits(executor1)
        trade = tm.get_active_trade("RUN4-USDT")
        self.assertAlmostEqual(trade["stop_loss"], 108.2, places=1)

        # Second tick, after the throttle window: price pulls back to 107 - still above
        # the trailing stop (no SL hit) and momentum still reads healthy - stop must not loosen.
        with patch.object(main, "TRAIL_UPDATE_MIN_INTERVAL_SECONDS", 0.0):
            executor2 = FakeExecutor("RUN4-USDT", "LONG", qty=1.0, market_price=107.0)
            pullback_snapshot = {"price": 107.0, "atr_raw": 1.0, "rsi": 55.0, "macd_hist": 0.1, "ema20": 106.0, "volume_ratio": 1.2}
            with patch("scanner.gather_coin_analysis", return_value=(object(), pullback_snapshot)):
                main.manage_runner_exits(executor2)

        trade_after = tm.get_active_trade("RUN4-USDT")
        self.assertAlmostEqual(trade_after["stop_loss"], 108.2, places=1)
        self.assertEqual(len(executor2.stop_orders_placed), 0)

    def test_bad_klines_glitch_does_not_close_or_journal_a_fake_profit(self):
        """Reproduces the real BANK-USDT incident: entry 0.04182, a glitched snapshot
        price of 0.38383 (~9x, matching the actual bad exchange tick observed) must be
        discarded rather than trusted for a momentum-exit close."""
        import main
        import trade_manager as tm

        _seed_runner_trade("BANK-USDT", "LONG", entry_price=0.04182, stop_loss=0.04182, quantity=5457.5)
        executor = FakeExecutor("BANK-USDT", "LONG", qty=5457.5, market_price=0.04232)

        glitched_snapshot = {
            "price": 0.38383, "atr_raw": 0.001, "rsi": 40.0, "macd_hist": -0.2,
            "ema20": 0.38, "volume_ratio": 1.0,
        }
        with patch("scanner.gather_coin_analysis", return_value=(object(), glitched_snapshot)):
            main.manage_runner_exits(executor)

        # No market close, no stop replace, no close event - the position stays open,
        # untouched, waiting for a trustworthy price on the next tick instead.
        self.assertEqual(len(executor.market_closes), 0)
        self.assertEqual(len(executor.stop_orders_placed), 0)
        self.assertIsNotNone(tm.get_active_trade("BANK-USDT"))
        closes = [e for e in tm.load_trade_log() if e.get("event") == "close" and e.get("symbol") == "BANK-USDT"]
        self.assertEqual(len(closes), 0)

    def test_coti_style_glitch_within_the_wide_bound_still_caught_by_ticker_disagreement(self):
        """Reproduces the real COTI-USDT incident: a ~49% klines glitch that's within
        the (now-tightened) 20% vs-entry bound would still slip through on entry-price
        comparison alone if the ticker had also drifted that far - but a HEALTHY ticker
        (agreeing with entry) disagreeing sharply with the klines snapshot must still
        reject it via the cross-check."""
        import main
        import trade_manager as tm

        _seed_runner_trade("COTI-USDT", "LONG", entry_price=0.014938, stop_loss=0.014938, quantity=10000.0)
        executor = FakeExecutor("COTI-USDT", "LONG", qty=10000.0, market_price=0.015100)

        glitched_snapshot = {
            "price": 0.007625, "atr_raw": 0.0003, "rsi": 40.0, "macd_hist": -0.001,
            "ema20": 0.0076, "volume_ratio": 1.0,
        }
        with patch("scanner.gather_coin_analysis", return_value=(object(), glitched_snapshot)):
            main.manage_runner_exits(executor)

        self.assertEqual(len(executor.market_closes), 0)
        self.assertIsNotNone(tm.get_active_trade("COTI-USDT"))
        closes = [e for e in tm.load_trade_log() if e.get("event") == "close" and e.get("symbol") == "COTI-USDT"]
        self.assertEqual(len(closes), 0)

    def test_real_pump_on_a_volatile_long_held_coin_is_no_longer_discarded(self):
        """Reproduces the real TUT-USDT case: entry 0.05804, a genuine (chart-
        confirmed) ~20.6% pump to ~0.070 after being held several hours - the old
        flat 20% cap discarded every tick, so the trailing stop never moved and the
        real profit was never protected. With an entry_snapshot.atr_percent on the
        trade and enough elapsed hold time, this must now be accepted and ratchet
        the trailing stop."""
        import main
        import trade_manager as tm

        entry_price = 0.05804
        _seed_runner_trade("TUT-USDT", "LONG", entry_price=entry_price, stop_loss=entry_price, quantity=1000.0)
        meta = tm.get_active_trade("TUT-USDT")["meta"]
        meta["entry_snapshot"] = {"atr_percent": 3.0}
        tm.update_trade("TUT-USDT", {"meta": meta})
        old_opened_at = (datetime.now(UTC) - timedelta(hours=15.0)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        tm.update_trade("TUT-USDT", {"opened_at": old_opened_at})

        market_price = 0.070
        executor = FakeExecutor("TUT-USDT", "LONG", qty=1000.0, market_price=market_price)
        good_snapshot = {"price": market_price, "atr_raw": 0.002, "rsi": 65.0, "macd_hist": 0.3, "ema20": 0.065, "volume_ratio": 2.0}
        with patch("scanner.gather_coin_analysis", return_value=(object(), good_snapshot)):
            main.manage_runner_exits(executor)

        # Trailing stop actually ratcheted instead of the tick being discarded.
        self.assertEqual(len(executor.stop_orders_placed), 1)
        trade = tm.get_active_trade("TUT-USDT")
        self.assertTrue(trade["meta"]["runner"]["trailing"]["active"])


if __name__ == "__main__":
    import unittest
    unittest.main()
