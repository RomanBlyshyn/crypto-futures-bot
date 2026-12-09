from datetime import UTC, datetime, timedelta

from tests.testutil import IsolatedCwdTestCase


def _candles(base_price, growth_per_step, n=30, start_time=1700000000000, step_ms=3600000):
    out = []
    for i in range(n):
        price = base_price * (1.0 + growth_per_step * i)
        out.append({"time": start_time + i * step_ms, "close": price})
    return out


class FakeClient:
    def __init__(self, klines_by_symbol):
        self.klines_by_symbol = klines_by_symbol
        self.calls = []

    def get_klines(self, symbol, timeframe, limit):
        self.calls.append(symbol)
        return self.klines_by_symbol.get(symbol, [])


class ShouldRunTests(IsolatedCwdTestCase):
    def test_true_when_never_run_before(self):
        import btc_correlation_observer as bco

        self.assertTrue(bco.should_run(12.0))

    def test_false_when_interval_not_elapsed(self):
        import btc_correlation_observer as bco

        now = datetime.now(UTC).replace(tzinfo=None)
        bco._save_state({"last_run_at": now.isoformat() + "Z"})

        self.assertFalse(bco.should_run(12.0, now=now + timedelta(hours=1)))

    def test_true_once_interval_elapsed(self):
        import btc_correlation_observer as bco

        now = datetime.now(UTC).replace(tzinfo=None)
        bco._save_state({"last_run_at": now.isoformat() + "Z"})

        self.assertTrue(bco.should_run(12.0, now=now + timedelta(hours=13)))


class RunObservationCycleTests(IsolatedCwdTestCase):
    def _client(self):
        return FakeClient({
            "BTC-USDT": _candles(50000.0, 0.01),
            "ETH-USDT": _candles(3000.0, 0.008),
            "XRP-USDT": _candles(0.5, 0.012),
            "QUIET-USDT": _candles(1.0, 0.0001),
        })

    def test_skips_entirely_when_throttled(self):
        import btc_correlation_observer as bco

        client = self._client()
        first = bco.run_observation_cycle(["XRP-USDT"], client, interval_hours=12.0)
        self.assertIsNotNone(first)

        second = bco.run_observation_cycle(["XRP-USDT"], client, interval_hours=12.0)
        self.assertIsNone(second)

    def test_appends_rows_to_history_not_overwrite(self):
        import btc_correlation_observer as bco

        client = self._client()
        now = datetime.now(UTC).replace(tzinfo=None)
        bco.run_observation_cycle(["XRP-USDT", "QUIET-USDT"], client, interval_hours=12.0, now=now)
        bco.run_observation_cycle(
            ["XRP-USDT"], client, interval_hours=12.0, now=now + timedelta(hours=13),
        )

        history = bco._load_history()
        symbols_seen = [r["symbol"] for r in history]
        self.assertEqual(symbols_seen.count("XRP-USDT"), 2)
        self.assertEqual(symbols_seen.count("QUIET-USDT"), 1)

    def test_never_records_reference_symbols_themselves(self):
        import btc_correlation_observer as bco

        client = self._client()
        bco.run_observation_cycle(["BTC-USDT", "ETH-USDT", "XRP-USDT"], client, interval_hours=12.0)

        history = bco._load_history()
        symbols_seen = {r["symbol"] for r in history}
        self.assertNotIn("BTC-USDT", symbols_seen)
        self.assertNotIn("ETH-USDT", symbols_seen)
        self.assertIn("XRP-USDT", symbols_seen)

    def test_row_shape_and_high_correlation_detected(self):
        import btc_correlation_observer as bco

        client = self._client()
        bco.run_observation_cycle(["XRP-USDT"], client, interval_hours=12.0)

        history = bco._load_history()
        row = history[0]
        self.assertEqual(row["symbol"], "XRP-USDT")
        self.assertIn("timestamp", row)
        self.assertGreater(row["corr_btc"], 0.9)
        self.assertEqual(row["classification_btc"], "HIGH")

    def test_returns_none_when_reference_fetch_fails(self):
        import btc_correlation_observer as bco

        client = FakeClient({})  # no BTC/ETH data at all
        result = bco.run_observation_cycle(["XRP-USDT"], client, interval_hours=12.0)
        self.assertIsNone(result)


class SummarizeSymbolHistoryTests(IsolatedCwdTestCase):
    def test_none_below_min_n(self):
        import btc_correlation_observer as bco

        bco._save_history([{"symbol": "XRP-USDT", "corr_btc": 0.8, "timestamp": "t1"}])
        self.assertIsNone(bco.summarize_symbol_history("XRP-USDT", min_n=2))

    def test_aggregates_across_observations(self):
        import btc_correlation_observer as bco

        bco._save_history([
            {"symbol": "XRP-USDT", "corr_btc": 0.8, "timestamp": "t1"},
            {"symbol": "XRP-USDT", "corr_btc": 0.6, "timestamp": "t2"},
            {"symbol": "OTHER-USDT", "corr_btc": 0.1, "timestamp": "t1"},
        ])

        summary = bco.summarize_symbol_history("XRP-USDT", min_n=2)
        self.assertEqual(summary["n_observations"], 2)
        self.assertAlmostEqual(summary["mean_corr_btc"], 0.7)
        self.assertEqual(summary["min_corr_btc"], 0.6)
        self.assertEqual(summary["max_corr_btc"], 0.8)


if __name__ == "__main__":
    import unittest
    unittest.main()
