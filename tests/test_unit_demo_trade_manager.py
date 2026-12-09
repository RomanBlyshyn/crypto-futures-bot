import os
from unittest.mock import patch

from tests.testutil import IsolatedCwdTestCase


class DemoJournalIsolationTests(IsolatedCwdTestCase):
    def test_open_trade_writes_to_demo_files_not_real_files(self):
        import demo_trade_manager as dtm

        dtm.open_trade(
            symbol="DEMO-USDT", side="LONG", entry_price=100.0, quantity=1.0,
            stop_loss=97.0, take_profits={"tp1": 103.0, "tp2": 105.0, "tp3": 107.0, "tp4": None},
            leverage=30,
        )

        self.assertTrue(os.path.exists("demo_active_trades.json"))
        self.assertTrue(os.path.exists("demo_trade_log.json"))
        self.assertFalse(os.path.exists("active_trades.json"))
        self.assertFalse(os.path.exists("trade_log.json"))

    def test_never_calls_coin_memory_register_trade_log_entry(self):
        import demo_trade_manager as dtm

        with patch("coin_memory.register_trade_log_entry") as mock_register:
            dtm.open_trade(
                symbol="DEMO2-USDT", side="LONG", entry_price=100.0, quantity=1.0,
                stop_loss=97.0, take_profits={"tp1": 103.0}, leverage=30,
            )
            dtm.close_trade(symbol="DEMO2-USDT", exit_price=103.0, reason="tp1_hit")

        mock_register.assert_not_called()


class VirtualBalanceTests(IsolatedCwdTestCase):
    def test_seeds_from_provided_default_only_once(self):
        import demo_trade_manager as dtm

        balance = dtm.get_virtual_balance(500.0)
        self.assertEqual(balance, 500.0)

        # A different "default" on a later call must NOT re-seed - it already exists.
        balance_again = dtm.get_virtual_balance(9999.0)
        self.assertEqual(balance_again, 500.0)

    def test_close_trade_updates_virtual_balance_with_profit(self):
        import demo_trade_manager as dtm

        dtm.get_virtual_balance(1000.0)
        dtm.open_trade(
            symbol="PNL-USDT", side="LONG", entry_price=100.0, quantity=2.0,
            stop_loss=97.0, take_profits={"tp1": 103.0}, leverage=30,
        )
        dtm.close_trade(symbol="PNL-USDT", exit_price=103.0, reason="tp1_hit")

        # gross profit = (103 - 100) * 2 = 6; entry_fee = 200*0.0005 = 0.10;
        # exit_fee = 206*0.0005 = 0.103; funding ~0 (no time elapsed in the test)
        # net = 1000 - 0.10 + (6 - 0.103) = 1005.797
        self.assertAlmostEqual(dtm.get_virtual_balance(1000.0), 1005.797, places=3)

    def test_partial_close_updates_virtual_balance_and_remaining_quantity(self):
        import demo_trade_manager as dtm

        dtm.get_virtual_balance(1000.0)
        dtm.open_trade(
            symbol="PARTIAL-USDT", side="LONG", entry_price=100.0, quantity=10.0,
            stop_loss=97.0, take_profits={"tp1": 103.0}, leverage=30,
        )
        dtm.log_partial_close(symbol="PARTIAL-USDT", exit_price=103.0, quantity=5.5, reason="tp1_hit")

        trade = dtm.get_active_trade("PARTIAL-USDT")
        self.assertAlmostEqual(trade["quantity"], 4.5, places=6)
        # gross profit = (103 - 100) * 5.5 = 16.5; entry_fee = 1000*0.0005 = 0.5;
        # exit_fee = 566.5*0.0005 = 0.28325; funding ~0 (no time elapsed in the test)
        # net = 1000 - 0.5 + (16.5 - 0.28325) = 1015.71675
        self.assertAlmostEqual(dtm.get_virtual_balance(1000.0), 1015.71675, places=2)


class SummarizeTradeLogTests(IsolatedCwdTestCase):
    def test_win_rate_reflects_closed_trades(self):
        import demo_trade_manager as dtm

        dtm.open_trade(symbol="A-USDT", side="LONG", entry_price=100.0, quantity=1.0, stop_loss=97.0, leverage=30)
        dtm.close_trade(symbol="A-USDT", exit_price=103.0, reason="tp_hit")

        dtm.open_trade(symbol="B-USDT", side="LONG", entry_price=100.0, quantity=1.0, stop_loss=97.0, leverage=30)
        dtm.close_trade(symbol="B-USDT", exit_price=97.0, reason="sl_hit")

        summary = dtm.summarize_trade_log()
        self.assertEqual(summary["realized_events"], 2)
        self.assertEqual(summary["wins"], 1)
        self.assertEqual(summary["losses"], 1)
        self.assertAlmostEqual(summary["win_rate"], 50.0, places=2)


if __name__ == "__main__":
    import unittest
    unittest.main()
