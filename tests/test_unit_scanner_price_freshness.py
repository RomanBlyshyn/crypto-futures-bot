import time

from tests.testutil import IsolatedCwdTestCase


def _make_candles(n=250, base=100.0, with_time=False, interval_seconds=3600, end_time_ms=None):
    candles = []
    if end_time_ms is None:
        end_time_ms = time.time() * 1000
    for i in range(n):
        close = base + i * 0.05
        candle = {
            "open": close - 0.02,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": 1000.0 + i,
        }
        if with_time:
            # index n-1 is the most recent (ascending order, matches bingx.get_klines'
            # 2026-08-07 fix - candles sorted ascending, forming candle already dropped).
            candle["time"] = end_time_ms - (n - 1 - i) * interval_seconds * 1000
        candles.append(candle)
    return candles


class FakeClient:
    def __init__(self, candles=None):
        self._candles = candles if candles is not None else _make_candles()

    def get_klines(self, symbol, timeframe, limit):
        return self._candles


class FakeClientWithTicker(FakeClient):
    def __init__(self, candles=None, ticker_price=100.0):
        super().__init__(candles)
        self.ticker_price = ticker_price

    def get_ticker(self, symbol):
        return {"lastPrice": str(self.ticker_price), "closeTime": time.time() * 1000}


class FakeClientKlinesRaise:
    def get_klines(self, symbol, timeframe, limit):
        raise RuntimeError("exchange unavailable")


class GatherCoinAnalysisFreshnessTests(IsolatedCwdTestCase):
    """2026-08-07 market-data-pipeline ТЗ: freshness is now a timestamp question, not
    a price-vs-live-ticker comparison - the real 2026-08-07 AAVE-USDT root cause
    turned out to be bingx.get_klines returning reverse-ordered candles (fixed at the
    source), not a legitimate price/ticker mismatch. This is a second, independent
    line of defense against genuinely stale data from the exchange."""

    def test_stale_last_candle_is_discarded(self):
        import scanner

        # last candle's own timestamp is ~10 days old - the actual AAVE-USDT failure
        # mode (a stale exchange response), now caught by its own timestamp instead of
        # inferring staleness from a price/ticker mismatch.
        stale_end = time.time() * 1000 - 10 * 24 * 3600 * 1000
        client = FakeClient(_make_candles(with_time=True, end_time_ms=stale_end))
        df, analysis = scanner.gather_coin_analysis("AAVE-USDT", exchange_client=client)

        self.assertIsNone(df)
        self.assertIsNone(analysis)

    def test_fresh_last_candle_is_kept_regardless_of_price_move(self):
        import scanner

        # A huge price move (base=100 -> close ~112) no longer matters by itself -
        # only the candle's own timestamp does. This is exactly the case the old
        # ticker-comparison check could false-positive on for a genuinely volatile coin.
        client = FakeClient(_make_candles(with_time=True))
        df, analysis = scanner.gather_coin_analysis("AAVE-USDT", exchange_client=client)

        self.assertIsNotNone(df)
        self.assertIsNotNone(analysis)

    def test_missing_timestamp_fails_open(self):
        """No "time" field at all (e.g. an exchange response shape change) must not
        block scanning - same fail-open policy as the old ticker-fetch-failure case."""
        import scanner

        client = FakeClient(_make_candles(with_time=False))
        df, analysis = scanner.gather_coin_analysis("AAVE-USDT", exchange_client=client)

        self.assertIsNotNone(df)
        self.assertIsNotNone(analysis)


class IsRecentClosedCandleTests(IsolatedCwdTestCase):
    def test_fresh_candle_is_recent(self):
        import scanner

        now_ms = time.time() * 1000
        candle_time = now_ms - scanner.TIMEFRAME_SECONDS  # opened one interval ago, just closed
        self.assertTrue(scanner._is_recent_closed_candle(candle_time, now_ms=now_ms))

    def test_very_old_candle_is_not_recent(self):
        import scanner

        now_ms = time.time() * 1000
        candle_time = now_ms - 250 * scanner.TIMEFRAME_SECONDS * 1000  # 250 intervals ago
        self.assertFalse(scanner._is_recent_closed_candle(candle_time, now_ms=now_ms))

    def test_missing_or_invalid_timestamp_fails_open(self):
        import scanner

        self.assertTrue(scanner._is_recent_closed_candle(None))
        self.assertTrue(scanner._is_recent_closed_candle("not-a-number"))
        self.assertTrue(scanner._is_recent_closed_candle(0))


class DataQualityLoggingTests(IsolatedCwdTestCase):
    """Data-quality logging (2026-08-07, follow-up to the market-data-pipeline
    ТЗ) - every gather_coin_analysis exit path must append a diagnostic record,
    and none of it may feed back into the accept/reject decision itself."""

    def setUp(self):
        super().setUp()
        import scanner
        scanner.reset_data_quality_log()

    def test_successful_analysis_records_candle_and_ticker_fields(self):
        import scanner

        client = FakeClientWithTicker(_make_candles(with_time=True, base=100.0), ticker_price=100.2)
        scanner.gather_coin_analysis("AAVE-USDT", exchange_client=client)

        records = scanner.get_data_quality_records()
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record["symbol"], "AAVE-USDT")
        self.assertEqual(record["timeframe"], scanner.TIMEFRAME)
        self.assertIsNone(record["skip_reason"])
        self.assertIsNotNone(record["candle_close_price"])
        self.assertIsNotNone(record["live_ticker_price"])
        self.assertIsNotNone(record["price_diff_pct"])
        self.assertIsNotNone(record["latency_ms"])
        self.assertIsNotNone(record["snapshot_age_seconds"])

    def test_stale_candle_records_skip_reason(self):
        import scanner

        stale_end = time.time() * 1000 - 10 * 24 * 3600 * 1000
        client = FakeClientWithTicker(_make_candles(with_time=True, end_time_ms=stale_end))
        scanner.gather_coin_analysis("AAVE-USDT", exchange_client=client)

        records = scanner.get_data_quality_records()
        self.assertEqual(records[0]["skip_reason"], "stale_candle")

    def test_insufficient_history_records_skip_reason(self):
        import scanner

        client = FakeClient(_make_candles(n=10))
        scanner.gather_coin_analysis("AAVE-USDT", exchange_client=client)

        records = scanner.get_data_quality_records()
        self.assertEqual(records[0]["skip_reason"], "insufficient_history")

    def test_api_error_records_skip_reason_and_still_raises(self):
        import scanner

        client = FakeClientKlinesRaise()
        with self.assertRaises(RuntimeError):
            scanner.gather_coin_analysis("AAVE-USDT", exchange_client=client)

        records = scanner.get_data_quality_records()
        self.assertEqual(records[0]["skip_reason"], "api_error")

    def test_ticker_fetch_failure_does_not_block_analysis(self):
        """Diagnostic-only ticker read - a failure here must never reject the scan,
        only leave the ticker/price-diff fields empty in the log."""
        import scanner

        client = FakeClient(_make_candles(with_time=True))  # no get_ticker defined at all
        df, analysis = scanner.gather_coin_analysis("AAVE-USDT", exchange_client=client)

        self.assertIsNotNone(df)
        records = scanner.get_data_quality_records()
        self.assertIsNone(records[0]["live_ticker_price"])
        self.assertIsNone(records[0]["skip_reason"])

    def test_summarize_counts_each_skip_reason_separately(self):
        import scanner

        scanner.gather_coin_analysis("OK-USDT", exchange_client=FakeClientWithTicker(_make_candles(with_time=True)))
        scanner.gather_coin_analysis("SHORT-USDT", exchange_client=FakeClient(_make_candles(n=10)))
        stale_end = time.time() * 1000 - 10 * 24 * 3600 * 1000
        scanner.gather_coin_analysis("STALE-USDT", exchange_client=FakeClientWithTicker(_make_candles(with_time=True, end_time_ms=stale_end)))

        summary = scanner.summarize_data_quality()
        self.assertEqual(summary["scanned"], 3)
        self.assertEqual(summary["analyzed"], 1)
        self.assertEqual(summary["skipped"], 2)
        self.assertEqual(summary["insufficient_history"], 1)
        self.assertEqual(summary["freshness_failures"], 1)


if __name__ == "__main__":
    import unittest
    unittest.main()
