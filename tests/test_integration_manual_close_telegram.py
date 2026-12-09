"""2026-08-30: "Закрити позицію" Telegram button on the implausible-runner-price
alert (main._maybe_alert_implausible_runner_price / telegram_bot.make_close_
position_button) - lets the user close a flagged position in one tap instead of
asking Claude to do it by hand, the same three actions (real market close, plain
demo close, breakout-shadow close+migrate-into-demo) done manually all session."""
from unittest.mock import patch

from tests.testutil import IsolatedCwdTestCase

AUTHORIZED_CHAT_ID = 555


class FakeClient:
    def __init__(self, price):
        self.price = price

    def get_ticker(self, symbol):
        return {"price": self.price}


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
        self.market_closes.append((symbol, side, position_side, quantity))
        return {"ok": True}


def _seed(manager, symbol, side, entry_price, quantity, trade_id=None, **extra):
    trade = {
        "trade_id": trade_id or f"{symbol}-1",
        "symbol": symbol,
        "side": side,
        "entry_price": entry_price,
        "quantity": quantity,
        "stop_loss": entry_price * (0.97 if side == "LONG" else 1.03),
        "take_profits": {"tp1": None, "tp2": None, "tp3": None, "tp4": None},
        "leverage": 10,
        "margin": 10.0,
        "opened_at": "2026-08-30T00:00:00Z",
        "status": "OPEN",
        "meta": {"source": "BOT_RECOMMENDED"},
    }
    trade.update(extra)
    manager.add_active_trade(symbol, trade)
    return trade


class ManualCloseFromTelegramRealTests(IsolatedCwdTestCase):
    def test_closes_real_long_position_and_reports_pnl(self):
        import main
        import trade_manager as tm

        _seed(tm, "RCLOSE-USDT", "LONG", entry_price=100.0, quantity=2.0)
        executor = FakeExecutor("RCLOSE-USDT", "LONG", qty=2.0, market_price=110.0)

        toast = main._manual_close_from_telegram(executor, "RCLOSE-USDT", "real")

        self.assertIn("RCLOSE-USDT", toast)
        self.assertIn("+10.00%", toast)
        self.assertEqual(executor.market_closes, [("RCLOSE-USDT", "SELL", "LONG", 2.0)])
        self.assertIsNone(tm.get_active_trade("RCLOSE-USDT"))
        closes = [e for e in tm.load_trade_log() if e.get("event") == "close" and e.get("symbol") == "RCLOSE-USDT"]
        self.assertEqual(len(closes), 1)
        self.assertEqual(closes[0]["reason"], "manual_close_by_user")

    def test_short_side_closes_with_buy_order(self):
        import main
        import trade_manager as tm

        _seed(tm, "RSHORT-USDT", "SHORT", entry_price=100.0, quantity=1.0)
        executor = FakeExecutor("RSHORT-USDT", "SHORT", qty=1.0, market_price=90.0)

        main._manual_close_from_telegram(executor, "RSHORT-USDT", "real")

        self.assertEqual(executor.market_closes[0][1], "BUY")
        self.assertEqual(executor.market_closes[0][2], "SHORT")

    def test_no_active_trade_reports_already_closed_without_ordering(self):
        import main

        executor = FakeExecutor("GONE-USDT", "LONG", qty=1.0, market_price=100.0)
        toast = main._manual_close_from_telegram(executor, "GONE-USDT", "real")

        self.assertIn("вже закрита", toast)
        self.assertEqual(executor.market_closes, [])

    def test_zero_exchange_quantity_does_not_place_new_order(self):
        """Position already flat on the exchange (e.g. a resting SL/TP already
        filled) - same fail-safe as manage_stale_pretp1_positions: don't place a
        second closing order, reconciliation elsewhere picks up the journal."""
        import main
        import trade_manager as tm

        _seed(tm, "ALREADYFLAT-USDT", "LONG", entry_price=100.0, quantity=1.0)
        executor = FakeExecutor("ALREADYFLAT-USDT", "LONG", qty=0.0, market_price=100.0)

        toast = main._manual_close_from_telegram(executor, "ALREADYFLAT-USDT", "real")

        self.assertIn("вже закрита на біржі", toast)
        self.assertEqual(executor.market_closes, [])

    def test_cancels_open_stop_orders_after_market_close(self):
        import main
        import trade_manager as tm

        _seed(tm, "CANCELCHECK-USDT", "LONG", entry_price=100.0, quantity=1.0)
        executor = FakeExecutor("CANCELCHECK-USDT", "LONG", qty=1.0, market_price=105.0)
        executor.get_open_orders = lambda symbol=None: [
            {"orderId": "111", "symbol": "CANCELCHECK-USDT", "positionSide": "LONG", "type": "STOP_MARKET"},
        ]

        main._manual_close_from_telegram(executor, "CANCELCHECK-USDT", "real")

        self.assertIn("111", executor.canceled_order_ids)


class ManualCloseFromTelegramDemoTests(IsolatedCwdTestCase):
    def test_closes_regular_demo_trade_without_migration(self):
        import main
        import demo_trade_manager as dtm

        _seed(dtm, "DCLOSE-USDT", "LONG", entry_price=50.0, quantity=4.0)
        executor = FakeExecutor("DCLOSE-USDT", "LONG", qty=4.0, market_price=55.0)

        toast = main._manual_close_from_telegram(executor, "DCLOSE-USDT", "demo")

        self.assertIn("DCLOSE-USDT", toast)
        self.assertIsNone(dtm.get_active_trade("DCLOSE-USDT"))
        closes = [e for e in dtm.load_trade_log() if e.get("event") == "close" and e.get("symbol") == "DCLOSE-USDT"]
        self.assertEqual(len(closes), 1)
        self.assertIsNone(closes[0]["meta"].get("migrated_from"))

    def test_no_active_demo_trade_reports_already_closed(self):
        import main

        executor = FakeExecutor("DGONE-USDT", "LONG", qty=1.0, market_price=100.0)
        toast = main._manual_close_from_telegram(executor, "DGONE-USDT", "demo")

        self.assertIn("вже закрита", toast)


class ManualCloseFromTelegramShadowMigrationTests(IsolatedCwdTestCase):
    """Regression coverage for the balance-under-credit bug caught live on
    2026-08-29: migrating a shadow close into the general demo book must apply
    the migrated events' net effect (entry_fee at open, profit at each partial/
    close) to demo_state.json's virtual_balance, not just append to the log."""

    def test_shadow_close_migrates_full_chain_and_updates_balance(self):
        import main
        import breakout_shadow_manager as bsm
        import demo_trade_manager as dtm

        trade_id = "SHADOWCLOSE-USDT-1"
        _seed(
            bsm, "SHADOWCLOSE-USDT", "LONG", entry_price=10.0, quantity=1.0,
            trade_id=trade_id, entry_fee=0.05,
        )
        # A prior TP1 partial fill already sitting in the shadow log - part of
        # the chain that must migrate alongside the final close.
        bsm.append_trade_log({
            "id": "partial-1", "event": "partial_close", "trade_id": trade_id,
            "timestamp": "2026-08-30T00:30:00Z", "symbol": "SHADOWCLOSE-USDT",
            "side": "LONG", "entry_price": 10.0, "exit_price": 10.5, "quantity": 0.3,
            "profit": 0.15, "reason": "tp1_hit", "status": "PARTIAL_CLOSED",
            "meta": {}, "source": "BREAKOUT_SHADOW",
        })
        bsm.append_trade_log({
            "id": "open-1", "event": "open", "trade_id": trade_id,
            "timestamp": "2026-08-30T00:00:00Z", "symbol": "SHADOWCLOSE-USDT",
            "side": "LONG", "entry_price": 10.0, "quantity": 1.0, "entry_fee": 0.05,
            "status": "OPEN", "meta": {}, "source": "BREAKOUT_SHADOW",
        })

        starting_balance = dtm.get_virtual_balance(1000.0)
        executor = FakeExecutor("SHADOWCLOSE-USDT", "LONG", qty=1.0, market_price=11.0)

        toast = main._manual_close_from_telegram(executor, "SHADOWCLOSE-USDT", "breakout_shadow")

        self.assertIn("SHADOWCLOSE-USDT", toast)
        self.assertIsNone(bsm.get_active_trade("SHADOWCLOSE-USDT"))

        migrated = [e for e in dtm.load_trade_log() if e.get("trade_id") == trade_id]
        self.assertEqual({e["event"] for e in migrated}, {"open", "partial_close", "close"})
        for e in migrated:
            self.assertEqual(e["meta"]["migrated_from"], "BREAKOUT_SHADOW")
            self.assertEqual(e["source"], "DEMO")

        close_event = next(e for e in migrated if e["event"] == "close")
        expected_balance = starting_balance - 0.05 + 0.15 + close_event["profit"]
        self.assertAlmostEqual(dtm.get_virtual_balance(1000.0), expected_balance, places=6)

    def test_no_active_shadow_trade_reports_already_closed(self):
        import main

        executor = FakeExecutor("SGONE-USDT", "LONG", qty=1.0, market_price=100.0)
        toast = main._manual_close_from_telegram(executor, "SGONE-USDT", "breakout_shadow")

        self.assertIn("вже закрита", toast)

    def test_does_not_pull_real_trade_log_rows_into_demo(self):
        """2026-08-30 regression: _migrate_shadow_close_to_demo used to call the
        bare `load_trade_log()`, which in main.py's namespace resolves to
        trade_manager.load_trade_log (the REAL log, imported at module top) -
        not demo_trade_manager's. Every migration silently overwrote demo_trade_
        log.json with the entire REAL log plus just that one migrated trade,
        discarding whatever real demo history existed and injecting unrelated
        real-money rows into the demo book. Caught live on 2026-08-30 (all 1008
        real rows found inside demo_trade_log.json). This test seeds distinct,
        identifiable content in the REAL log (trade_manager) specifically so the
        bug would have been caught here - an empty real log (like every other
        test in this file relies on via IsolatedCwdTestCase's isolation) hides it."""
        import main
        import breakout_shadow_manager as bsm
        import demo_trade_manager as dtm
        import trade_manager as tm

        tm.append_trade_log({
            "id": "REAL-CANARY-ROW", "event": "close", "trade_id": "REAL-COIN-USDT-999",
            "symbol": "REAL-COIN-USDT", "side": "LONG", "profit": 12345.0,
        })

        trade_id = "SHADOWCLEAN-USDT-1"
        _seed(bsm, "SHADOWCLEAN-USDT", "LONG", entry_price=10.0, quantity=1.0, trade_id=trade_id)
        bsm.append_trade_log({
            "id": "open-clean", "event": "open", "trade_id": trade_id,
            "timestamp": "2026-08-30T00:00:00Z", "symbol": "SHADOWCLEAN-USDT",
            "side": "LONG", "entry_price": 10.0, "quantity": 1.0, "entry_fee": 0.05,
            "status": "OPEN", "meta": {}, "source": "BREAKOUT_SHADOW",
        })
        executor = FakeExecutor("SHADOWCLEAN-USDT", "LONG", qty=1.0, market_price=11.0)

        main._manual_close_from_telegram(executor, "SHADOWCLEAN-USDT", "breakout_shadow")

        demo_log_ids = {e["id"] for e in dtm.load_trade_log()}
        self.assertNotIn("REAL-CANARY-ROW", demo_log_ids)
        real_log_ids = {e["id"] for e in tm.load_trade_log()}
        self.assertIn("REAL-CANARY-ROW", real_log_ids, "real log itself must stay untouched")


class MakeClosePositionButtonTests(IsolatedCwdTestCase):
    def test_registers_symbol_and_book_and_returns_inline_keyboard(self):
        from telegram_bot import make_close_position_button, load_callback_payload

        markup = make_close_position_button("BTC-USDT", "breakout_shadow")
        button = markup["inline_keyboard"][0][0]
        self.assertIn("close_position|", button["callback_data"])

        token = button["callback_data"].split("|", 1)[1]
        record = load_callback_payload(token)
        self.assertEqual(record["action"], "close_position")
        self.assertEqual(record["payload"], {"symbol": "BTC-USDT", "book": "breakout_shadow"})


class AlertAttachesCloseButtonTests(IsolatedCwdTestCase):
    def test_real_alert_attaches_book_real_button(self):
        import main
        import trade_manager as tm

        trade = _seed(tm, "ALERTREAL-USDT", "LONG", entry_price=100.0, quantity=1.0)
        with patch("main.send_message", return_value=True) as mock_send:
            main._maybe_alert_implausible_runner_price(
                "ALERTREAL-USDT", trade, entry_price=100.0, candidate_price=135.0, tolerance_pct=20.0,
            )

        reply_markup = mock_send.call_args.kwargs.get("reply_markup") or mock_send.call_args[0][1]
        button = reply_markup["inline_keyboard"][0][0]
        from telegram_bot import load_callback_payload
        token = button["callback_data"].split("|", 1)[1]
        self.assertEqual(load_callback_payload(token)["payload"]["book"], "real")

    def test_demo_alert_explicit_book_overrides_is_demo_default(self):
        import main
        import trade_manager as tm

        trade = _seed(tm, "ALERTSHADOW-USDT", "LONG", entry_price=100.0, quantity=1.0)
        with patch("main.send_message", return_value=True) as mock_send:
            main._maybe_alert_implausible_runner_price(
                "ALERTSHADOW-USDT", trade, entry_price=100.0, candidate_price=135.0, tolerance_pct=20.0,
                is_demo=True, book="breakout_shadow",
            )

        reply_markup = mock_send.call_args.kwargs.get("reply_markup") or mock_send.call_args[0][1]
        button = reply_markup["inline_keyboard"][0][0]
        from telegram_bot import load_callback_payload
        token = button["callback_data"].split("|", 1)[1]
        self.assertEqual(load_callback_payload(token)["payload"]["book"], "breakout_shadow")


def _callback_update(update_id, chat_id, data, callback_id="cb1"):
    return {
        "update_id": update_id,
        "callback_query": {"id": callback_id, "data": data, "message": {"chat": {"id": chat_id}}},
    }


class ClosePositionCallbackDispatchTests(IsolatedCwdTestCase):
    def test_button_press_closes_demo_trade_and_answers_callback(self):
        import main
        import demo_trade_manager as dtm
        from telegram_bot import make_close_position_button

        _seed(dtm, "CBCLOSE-USDT", "LONG", entry_price=50.0, quantity=2.0)
        markup = make_close_position_button("CBCLOSE-USDT", "demo")
        callback_data = markup["inline_keyboard"][0][0]["callback_data"]
        update = _callback_update(1, AUTHORIZED_CHAT_ID, callback_data)
        executor = FakeExecutor("CBCLOSE-USDT", "LONG", qty=2.0, market_price=60.0)

        with patch.object(main, "CHAT_ID", str(AUTHORIZED_CHAT_ID)), \
             patch.object(main, "get_updates", return_value=[update]), \
             patch.object(main, "answer_callback_query") as mock_answer, \
             patch.object(main, "send_message") as mock_send:
            main.process_callback_updates(executor=executor, account_info={}, symbol_limits={}, update_offset=None)

        self.assertIsNone(dtm.get_active_trade("CBCLOSE-USDT"))
        mock_answer.assert_called_once()
        self.assertIn("CBCLOSE-USDT", mock_answer.call_args.kwargs.get("text") or mock_answer.call_args[0][1])
        mock_send.assert_called_once()

    def test_token_removed_so_a_second_tap_reports_stale(self):
        import main
        import demo_trade_manager as dtm
        from telegram_bot import make_close_position_button, load_callback_payload

        _seed(dtm, "ONETAP-USDT", "LONG", entry_price=50.0, quantity=1.0)
        markup = make_close_position_button("ONETAP-USDT", "demo")
        callback_data = markup["inline_keyboard"][0][0]["callback_data"]
        token = callback_data.split("|", 1)[1]
        update = _callback_update(1, AUTHORIZED_CHAT_ID, callback_data)
        executor = FakeExecutor("ONETAP-USDT", "LONG", qty=1.0, market_price=55.0)

        with patch.object(main, "CHAT_ID", str(AUTHORIZED_CHAT_ID)), \
             patch.object(main, "get_updates", return_value=[update]), \
             patch.object(main, "answer_callback_query"), \
             patch.object(main, "send_message"):
            main.process_callback_updates(executor=executor, account_info={}, symbol_limits={}, update_offset=None)

        self.assertIsNone(load_callback_payload(token))
