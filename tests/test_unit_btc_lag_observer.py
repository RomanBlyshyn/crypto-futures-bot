from datetime import UTC, datetime, timedelta

from tests.testutil import IsolatedCwdTestCase


class FakeClient:
    def __init__(self, prices):
        self.prices = dict(prices)
        self.calls = []

    def get_ticker(self, symbol):
        self.calls.append(symbol)
        price = self.prices.get(symbol)
        if price is None:
            return {}
        return {"lastPrice": str(price)}

    def set_price(self, symbol, price):
        self.prices[symbol] = price


class GetWatchlistTests(IsolatedCwdTestCase):
    def test_empty_when_no_correlation_history_yet(self):
        import btc_lag_observer as blo

        self.assertEqual(blo.get_watchlist(10), [])

    def test_ranks_by_mean_corr_btc_descending(self):
        import btc_correlation_observer as bco
        import btc_lag_observer as blo

        bco._save_history([
            {"symbol": "XRP-USDT", "corr_btc": 0.8, "timestamp": "t1"},
            {"symbol": "XRP-USDT", "corr_btc": 0.9, "timestamp": "t2"},
            {"symbol": "QUIET-USDT", "corr_btc": 0.1, "timestamp": "t1"},
            {"symbol": "QUIET-USDT", "corr_btc": 0.05, "timestamp": "t2"},
        ])

        self.assertEqual(blo.get_watchlist(10), ["XRP-USDT", "QUIET-USDT"])

    def test_excludes_symbols_below_min_observations(self):
        import btc_correlation_observer as bco
        import btc_lag_observer as blo

        bco._save_history([{"symbol": "ONE-SAMPLE-USDT", "corr_btc": 0.99, "timestamp": "t1"}])

        self.assertEqual(blo.get_watchlist(10, min_observations=2), [])

    def test_respects_size_cap(self):
        import btc_correlation_observer as bco
        import btc_lag_observer as blo

        bco._save_history([
            {"symbol": f"SYM{i}-USDT", "corr_btc": 0.5, "timestamp": "t1"}
            for i in range(5)
        ] + [
            {"symbol": f"SYM{i}-USDT", "corr_btc": 0.5, "timestamp": "t2"}
            for i in range(5)
        ])

        self.assertEqual(len(blo.get_watchlist(2)), 2)


class PollTests(IsolatedCwdTestCase):
    def _now(self):
        return datetime.now(UTC).replace(tzinfo=None, microsecond=0)

    def test_first_poll_only_records_reference_price_no_event(self):
        import btc_lag_observer as blo

        client = FakeClient({"BTC-USDT": 100000.0})
        result = blo.poll(client, watchlist=["XRP-USDT"], now=self._now())

        self.assertIsNone(result)
        self.assertEqual(blo._load_pending(), [])

    def test_throttled_when_called_again_before_poll_seconds_elapsed(self):
        import btc_lag_observer as blo

        client = FakeClient({"BTC-USDT": 100000.0})
        now = self._now()
        blo.poll(client, watchlist=["XRP-USDT"], poll_seconds=30.0, now=now)

        client.set_price("BTC-USDT", 101000.0)
        result = blo.poll(client, watchlist=["XRP-USDT"], poll_seconds=30.0, now=now + timedelta(seconds=10))

        self.assertIsNone(result)

    def test_small_move_under_threshold_opens_no_event(self):
        import btc_lag_observer as blo

        client = FakeClient({"BTC-USDT": 100000.0, "XRP-USDT": 0.5})
        now = self._now()
        blo.poll(client, watchlist=["XRP-USDT"], poll_seconds=30.0, move_threshold_pct=0.15, now=now)

        client.set_price("BTC-USDT", 100050.0)  # +0.05%, under the 0.15% threshold
        result = blo.poll(
            client, watchlist=["XRP-USDT"], poll_seconds=30.0, move_threshold_pct=0.15,
            now=now + timedelta(seconds=30),
        )

        self.assertIsNone(result)
        self.assertEqual(blo._load_pending(), [])

    def test_notable_move_opens_a_pending_record_per_watchlist_symbol(self):
        import btc_lag_observer as blo

        client = FakeClient({"BTC-USDT": 100000.0, "XRP-USDT": 0.5, "SOL-USDT": 200.0})
        now = self._now()
        blo.poll(client, watchlist=["XRP-USDT", "SOL-USDT"], poll_seconds=30.0, move_threshold_pct=0.15, now=now)

        client.set_price("BTC-USDT", 100500.0)  # +0.5%, over threshold
        result = blo.poll(
            client, watchlist=["XRP-USDT", "SOL-USDT"], poll_seconds=30.0, move_threshold_pct=0.15,
            horizons_seconds=(30, 60), now=now + timedelta(seconds=30),
        )

        self.assertIsNotNone(result)
        self.assertTrue(result["event_opened"])
        self.assertAlmostEqual(result["btc_move_pct"], 0.5, places=2)

        pending = blo._load_pending()
        symbols = {r["symbol"] for r in pending}
        self.assertEqual(symbols, {"XRP-USDT", "SOL-USDT"})
        for record in pending:
            self.assertEqual(record["horizons"], {"30": None, "60": None})

    def test_matures_a_horizon_once_due_and_computes_pct_of_btc_move(self):
        import btc_lag_observer as blo

        client = FakeClient({"BTC-USDT": 100000.0, "XRP-USDT": 1.0})
        now = self._now()
        blo.poll(client, watchlist=["XRP-USDT"], poll_seconds=30.0, move_threshold_pct=0.15, now=now)

        client.set_price("BTC-USDT", 101000.0)  # BTC +1%
        blo.poll(
            client, watchlist=["XRP-USDT"], poll_seconds=30.0, move_threshold_pct=0.15,
            horizons_seconds=(30,), now=now + timedelta(seconds=30),
        )

        # XRP replicates half of BTC's move (+0.5%) by the time the 30s horizon is due
        client.set_price("XRP-USDT", 1.005)
        result = blo.poll(
            client, watchlist=["XRP-USDT"], poll_seconds=30.0, move_threshold_pct=0.15,
            horizons_seconds=(30,), now=now + timedelta(seconds=61),
        )

        self.assertIsNotNone(result)
        self.assertEqual(result["matured"], 1)
        self.assertEqual(blo._load_pending(), [])

        history = blo._load_history()
        self.assertEqual(len(history), 1)
        row = history[0]
        self.assertEqual(row["symbol"], "XRP-USDT")
        horizon_result = row["horizons"]["30"]
        self.assertAlmostEqual(horizon_result["symbol_move_pct"], 0.5, places=2)
        self.assertAlmostEqual(horizon_result["pct_of_btc_move"], 0.5, places=2)

    def test_record_only_matures_once_every_horizon_is_filled(self):
        import btc_lag_observer as blo

        client = FakeClient({"BTC-USDT": 100000.0, "XRP-USDT": 1.0})
        now = self._now()
        blo.poll(client, watchlist=["XRP-USDT"], poll_seconds=30.0, move_threshold_pct=0.15, now=now)

        client.set_price("BTC-USDT", 101000.0)
        blo.poll(
            client, watchlist=["XRP-USDT"], poll_seconds=30.0, move_threshold_pct=0.15,
            horizons_seconds=(30, 300), now=now + timedelta(seconds=30),
        )

        # Only the 30s horizon is due here - 300s is not yet, so the record must stay pending.
        result = blo.poll(
            client, watchlist=["XRP-USDT"], poll_seconds=30.0, move_threshold_pct=0.15,
            horizons_seconds=(30, 300), now=now + timedelta(seconds=61),
        )

        self.assertIsNotNone(result)
        self.assertEqual(result["matured"], 0)
        pending = blo._load_pending()
        self.assertEqual(len(pending), 1)
        self.assertIsNotNone(pending[0]["horizons"]["30"])
        self.assertIsNone(pending[0]["horizons"]["300"])


class SummarizeSymbolLagTests(IsolatedCwdTestCase):
    def test_none_below_min_n(self):
        import btc_lag_observer as blo

        blo._save_history([{
            "symbol": "XRP-USDT",
            "horizons": {"30": {"symbol_move_pct": 0.1, "pct_of_btc_move": 0.5}},
        }])

        self.assertIsNone(blo.summarize_symbol_lag("XRP-USDT", min_n=2))

    def test_averages_pct_of_btc_move_per_horizon(self):
        import btc_lag_observer as blo

        blo._save_history([
            {"symbol": "XRP-USDT", "horizons": {"30": {"symbol_move_pct": 0.1, "pct_of_btc_move": 0.4}}},
            {"symbol": "XRP-USDT", "horizons": {"30": {"symbol_move_pct": 0.2, "pct_of_btc_move": 0.6}}},
        ])

        summary = blo.summarize_symbol_lag("XRP-USDT", min_n=2)
        self.assertEqual(summary["n_observations"], 2)
        self.assertAlmostEqual(summary["by_horizon_seconds"]["30"], 0.5)


if __name__ == "__main__":
    import unittest
    unittest.main()
