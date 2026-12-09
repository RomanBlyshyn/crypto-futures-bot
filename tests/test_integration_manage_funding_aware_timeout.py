"""2026-08-30 funding-aware timeout (FUNDING_AWARE_TIMEOUT_ENABLED) - integration
tests for main.manage_funding_aware_timeout (real) mirroring test_integration_
manage_stale_pretp1_positions.py's FakeClient/FakeExecutor pattern, plus the
demo/breakout-shadow inline equivalent in demo_engine.check_demo_positions."""
from datetime import UTC, datetime, timedelta

from tests.testutil import IsolatedCwdTestCase


class FakeClient:
    def __init__(self, market_price, funding_rate=0.0, funding_minutes_away=999.0):
        self.market_price = market_price
        self.funding_rate = funding_rate
        self.funding_minutes_away = funding_minutes_away

    def get_ticker(self, symbol):
        return {"price": self.market_price}

    def get_premium_index(self, symbol):
        import time
        next_funding_ms = time.time() * 1000.0 + self.funding_minutes_away * 60000.0
        return {"lastFundingRate": str(self.funding_rate), "nextFundingTime": next_funding_ms}


class FakeExecutor:
    def __init__(self, symbol, side, qty, market_price, funding_rate=0.0, funding_minutes_away=999.0):
        self.symbol = symbol
        self.side = side
        self.qty = qty
        self.client = FakeClient(market_price, funding_rate, funding_minutes_away)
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


class ManageFundingAwareTimeoutRealTests(IsolatedCwdTestCase):
    def setUp(self):
        super().setUp()
        # 2026-09-04: FUNDING_AWARE_TIMEOUT_ENABLED now defaults to False (user's
        # own call, "хуйня ідея" - see config.py's comment) - this whole file
        # exists to validate the still-fully-implemented mechanism regardless of
        # its production default, same convention as WEEKEND_TRADING_GATE_ENABLED's
        # tests. test_disabled_flag_does_nothing overrides this back to False.
        import main
        from unittest.mock import patch
        patcher = patch.object(main, "FUNDING_AWARE_TIMEOUT_ENABLED", True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_held_under_lead_window_does_nothing(self):
        import main
        import trade_manager as tm

        _seed_pretp1_trade("EARLY-USDT", "LONG", entry_price=100.0, stop_loss=97.0, quantity=1.0, hours_ago=1.0)
        executor = FakeExecutor("EARLY-USDT", "LONG", qty=1.0, market_price=100.0, funding_rate=0.001)

        main.manage_funding_aware_timeout(executor)

        self.assertEqual(len(executor.market_closes), 0)
        self.assertIsNotNone(tm.get_active_trade("EARLY-USDT"))

    def test_unfavorable_rate_dodges_before_charge(self):
        import main
        import trade_manager as tm

        _seed_pretp1_trade("DODGE-USDT", "LONG", entry_price=100.0, stop_loss=97.0, quantity=1.0, hours_ago=8.0)
        executor = FakeExecutor("DODGE-USDT", "LONG", qty=1.0, market_price=100.5, funding_rate=0.001, funding_minutes_away=90.0)

        main.manage_funding_aware_timeout(executor)

        self.assertEqual(len(executor.market_closes), 1)
        self.assertIsNone(tm.get_active_trade("DODGE-USDT"))
        closes = [e for e in tm.load_trade_log() if e.get("event") == "close" and e.get("symbol") == "DODGE-USDT"]
        self.assertEqual(closes[0]["reason"], "funding_dodge")

    def test_favorable_imminent_crossing_does_not_close_yet(self):
        import main
        import trade_manager as tm

        _seed_pretp1_trade("WAITCOLLECT-USDT", "LONG", entry_price=100.0, stop_loss=97.0, quantity=1.0, hours_ago=8.0)
        executor = FakeExecutor(
            "WAITCOLLECT-USDT", "LONG", qty=1.0, market_price=100.5,
            funding_rate=-0.001, funding_minutes_away=2.0,
        )

        main.manage_funding_aware_timeout(executor)

        self.assertEqual(len(executor.market_closes), 0)
        self.assertIsNotNone(tm.get_active_trade("WAITCOLLECT-USDT"))

    def test_favorable_just_crossed_collects_and_closes(self):
        import main
        import trade_manager as tm

        _seed_pretp1_trade("COLLECTED-USDT", "LONG", entry_price=100.0, stop_loss=97.0, quantity=1.0, hours_ago=8.0)
        executor = FakeExecutor(
            "COLLECTED-USDT", "LONG", qty=1.0, market_price=100.5,
            funding_rate=-0.001, funding_minutes_away=-1.0,
        )

        main.manage_funding_aware_timeout(executor)

        self.assertEqual(len(executor.market_closes), 1)
        closes = [e for e in tm.load_trade_log() if e.get("event") == "close" and e.get("symbol") == "COLLECTED-USDT"]
        self.assertEqual(closes[0]["reason"], "funding_collected")

    def test_negligible_rate_closes_on_flat_schedule(self):
        import main
        import trade_manager as tm

        _seed_pretp1_trade("NEUTRAL-USDT", "LONG", entry_price=100.0, stop_loss=97.0, quantity=1.0, hours_ago=8.0)
        executor = FakeExecutor("NEUTRAL-USDT", "LONG", qty=1.0, market_price=100.5, funding_rate=0.0)

        main.manage_funding_aware_timeout(executor)

        closes = [e for e in tm.load_trade_log() if e.get("event") == "close" and e.get("symbol") == "NEUTRAL-USDT"]
        self.assertEqual(closes[0]["reason"], "funding_neutral_timeout")

    def test_past_tp1_position_is_never_touched(self):
        import main
        import trade_manager as tm

        _seed_pretp1_trade("RUNNER-USDT", "LONG", entry_price=100.0, stop_loss=99.0, quantity=1.0, hours_ago=8.0)
        tm.update_trade("RUNNER-USDT", {"meta": {"source": "BOT_RECOMMENDED", "be_moved": True}})
        executor = FakeExecutor("RUNNER-USDT", "LONG", qty=1.0, market_price=105.0, funding_rate=0.001, funding_minutes_away=1.0)

        main.manage_funding_aware_timeout(executor)

        self.assertEqual(len(executor.market_closes), 0)
        self.assertIsNotNone(tm.get_active_trade("RUNNER-USDT"))

    def test_disabled_flag_does_nothing(self):
        import main
        import trade_manager as tm
        from unittest.mock import patch

        _seed_pretp1_trade("OFFFLAG-USDT", "LONG", entry_price=100.0, stop_loss=97.0, quantity=1.0, hours_ago=8.0)
        executor = FakeExecutor("OFFFLAG-USDT", "LONG", qty=1.0, market_price=100.5, funding_rate=0.001, funding_minutes_away=1.0)

        with patch.object(main, "FUNDING_AWARE_TIMEOUT_ENABLED", False):
            main.manage_funding_aware_timeout(executor)

        self.assertEqual(len(executor.market_closes), 0)
        self.assertIsNotNone(tm.get_active_trade("OFFFLAG-USDT"))


def _seed_demo_pretp1_trade(manager, symbol, side, entry_price, stop_loss, quantity, hours_ago):
    trade = {
        "trade_id": f"{symbol}-1", "symbol": symbol, "side": side, "entry_price": entry_price,
        "quantity": quantity, "stop_loss": stop_loss,
        "take_profits": {"tp1": entry_price * 1.05 if side == "LONG" else entry_price * 0.95, "tp2": None, "tp3": None, "tp4": None},
        "leverage": 10, "margin": 10.0,
        "opened_at": (datetime.now(UTC) - timedelta(hours=hours_ago)).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "status": "OPEN", "meta": {"source": "DEMO", "be_moved": False, "tp_plan": {}},
    }
    manager.add_active_trade(symbol, trade)


class ManageFundingAwareTimeoutDemoTests(IsolatedCwdTestCase):
    def setUp(self):
        super().setUp()
        # 2026-09-04: see ManageFundingAwareTimeoutRealTests.setUp's comment -
        # same reasoning, demo_engine reads main.FUNDING_AWARE_TIMEOUT_ENABLED
        # dynamically so patching it on the main module covers this path too.
        import main
        from unittest.mock import patch
        patcher = patch.object(main, "FUNDING_AWARE_TIMEOUT_ENABLED", True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_demo_unfavorable_rate_dodges(self):
        import demo_engine as de
        import demo_trade_manager as dtm

        _seed_demo_pretp1_trade(dtm, "DDODGE-USDT", "LONG", entry_price=50.0, stop_loss=48.0, quantity=1.0, hours_ago=8.0)
        client = FakeClient(50.2, funding_rate=0.001, funding_minutes_away=90.0)

        de.check_demo_positions(client)

        self.assertIsNone(dtm.get_active_trade("DDODGE-USDT"))
        closes = [e for e in dtm.load_trade_log() if e.get("event") == "close" and e.get("symbol") == "DDODGE-USDT"]
        self.assertEqual(closes[0]["reason"], "funding_dodge")

    def test_shadow_book_uses_same_funding_logic(self):
        import demo_engine as de
        import breakout_shadow_manager as bsm

        _seed_demo_pretp1_trade(bsm, "SDODGE-USDT", "LONG", entry_price=50.0, stop_loss=48.0, quantity=1.0, hours_ago=8.0)
        client = FakeClient(50.2, funding_rate=0.001, funding_minutes_away=90.0)

        de.check_demo_positions(client, manager=bsm)

        self.assertIsNone(bsm.get_active_trade("SDODGE-USDT"))
        closes = [e for e in bsm.load_trade_log() if e.get("event") == "close" and e.get("symbol") == "SDODGE-USDT"]
        self.assertEqual(closes[0]["reason"], "funding_dodge")
