from datetime import UTC, datetime, timedelta

import pandas as pd

from tests.testutil import IsolatedCwdTestCase


def _retest_df():
    """Unlike setup_engine's own tests (which hand-pass a zones list),
    observe() runs detect_setup with NO zones override, so this fixture
    needs enough real history for detect_zones to find them itself: two
    swing highs at 100.0 (idx 10/25, clustering into one resistance zone)
    plus a third far above at 130.0 (idx 35, the room-to-target zone), then
    a fresh breakout+retest in the last two candles."""
    n = 45
    highs = [95.0] * n
    lows = [90.0] * n
    opens = [92.0] * n
    closes = [93.0] * n
    highs[10] = 100.0
    highs[25] = 100.0
    highs[35] = 130.0
    opens[43], highs[43], lows[43], closes[43] = 100.6, 100.8, 100.4, 100.5
    opens[44], highs[44], lows[44], closes[44] = 100.1, 100.3, 99.8, 100.2
    return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes})


class ClassifyMatrixTests(IsolatedCwdTestCase):
    def test_known_combos_map_to_expected_keys(self):
        import setup_disagreement_observer as sdo

        self.assertEqual(sdo.classify_matrix("LONG", "LONG"), "OLD_LONG_SETUP_LONG")
        self.assertEqual(sdo.classify_matrix("SHORT", "SHORT"), "OLD_SHORT_SETUP_SHORT")
        self.assertEqual(sdo.classify_matrix("LONG", "SHORT"), "OLD_LONG_SETUP_SHORT")
        self.assertEqual(sdo.classify_matrix("SHORT", "LONG"), "OLD_SHORT_SETUP_LONG")
        self.assertEqual(sdo.classify_matrix("WAIT", "LONG"), "OLD_WAIT_SETUP_LONG")
        self.assertEqual(sdo.classify_matrix("WAIT", "SHORT"), "OLD_WAIT_SETUP_SHORT")

    def test_unknown_combo_returns_none(self):
        import setup_disagreement_observer as sdo

        self.assertIsNone(sdo.classify_matrix("LONG", None))
        self.assertIsNone(sdo.classify_matrix(None, "LONG"))
        self.assertIsNone(sdo.classify_matrix("WAIT", "WAIT"))


class ObserveTests(IsolatedCwdTestCase):
    def test_enqueues_when_setup_found_and_disagrees(self):
        import setup_disagreement_observer as sdo

        # old core said SHORT, but this df resolves to a LONG breakout+retest
        item = sdo.observe("TEST-USDT", "SHORT", _retest_df(), entry_price=100.2, volume_ratio=2.0)

        self.assertIsNotNone(item)
        self.assertEqual(item["matrix_key"], "OLD_SHORT_SETUP_LONG")
        self.assertEqual(item["old_direction"], "SHORT")
        self.assertEqual(item["setup"]["direction"], "LONG")
        self.assertEqual(item["extreme_high"], 100.2)
        self.assertEqual(item["extreme_low"], 100.2)

        pending = sdo._load_pending()
        self.assertEqual(len(pending), 1)

    def test_no_op_when_no_setup_found(self):
        import setup_disagreement_observer as sdo

        flat_df = pd.DataFrame({
            "open": [99.0] * 10, "high": [99.5] * 10, "low": [98.5] * 10, "close": [99.0] * 10,
        })
        item = sdo.observe("TEST-USDT", "LONG", flat_df, entry_price=99.0)

        self.assertIsNone(item)
        self.assertEqual(sdo._load_pending(), [])

    def test_pending_batch_mode_does_not_touch_disk(self):
        import setup_disagreement_observer as sdo

        batch = []
        item = sdo.observe("TEST-USDT", "SHORT", _retest_df(), entry_price=100.2, volume_ratio=2.0, pending_batch=batch)

        self.assertEqual(len(batch), 1)
        self.assertIs(batch[0], item)
        self.assertEqual(sdo._load_pending(), [])  # nothing written yet

    def test_setup_cache_records_a_found_setup(self):
        """2026-08-28: the confluence gate (demo_engine._setup_engine_confirms)
        reuses this per-cycle cache instead of a second klines fetch/detect_setup
        call - see setup_cache's docstring."""
        import setup_disagreement_observer as sdo

        cache = {}
        sdo.observe("TEST-USDT", "SHORT", _retest_df(), entry_price=100.2, volume_ratio=2.0, setup_cache=cache)

        self.assertIn("TEST-USDT", cache)
        self.assertEqual(cache["TEST-USDT"]["direction"], "LONG")

    def test_setup_cache_records_none_when_no_setup_found(self):
        """A definitive "no setup" read must be cached too (as None), not left
        absent - an absent key means "never checked", not "checked, found nothing"."""
        import setup_disagreement_observer as sdo

        flat_df = pd.DataFrame({
            "open": [99.0] * 10, "high": [99.5] * 10, "low": [98.5] * 10, "close": [99.0] * 10,
        })
        cache = {}
        sdo.observe("TEST-USDT", "LONG", flat_df, entry_price=99.0, setup_cache=cache)

        self.assertIn("TEST-USDT", cache)
        self.assertIsNone(cache["TEST-USDT"])

    def test_setup_cache_records_none_on_detect_setup_exception(self):
        import setup_disagreement_observer as sdo
        from unittest.mock import patch

        cache = {}
        with patch("setup_engine.detect_setup", side_effect=RuntimeError("boom")):
            item = sdo.observe("TEST-USDT", "SHORT", _retest_df(), entry_price=100.2, setup_cache=cache)

        self.assertIsNone(item)
        self.assertIn("TEST-USDT", cache)
        self.assertIsNone(cache["TEST-USDT"])

    def test_no_cache_param_behaves_exactly_as_before(self):
        import setup_disagreement_observer as sdo

        item = sdo.observe("TEST-USDT", "SHORT", _retest_df(), entry_price=100.2, volume_ratio=2.0)
        self.assertIsNotNone(item)  # unchanged from test_enqueues_when_setup_found_and_disagrees


class ResolveDueTests(IsolatedCwdTestCase):
    def test_updates_running_extremes_every_call(self):
        import setup_disagreement_observer as sdo

        sdo.observe("TEST-USDT", "SHORT", _retest_df(), entry_price=100.2, volume_ratio=2.0)

        sdo.resolve_due({"TEST-USDT": 105.0})
        pending = sdo._load_pending()
        self.assertEqual(pending[0]["extreme_high"], 105.0)

        sdo.resolve_due({"TEST-USDT": 95.0})
        pending = sdo._load_pending()
        self.assertEqual(pending[0]["extreme_high"], 105.0)  # stays at the max ever seen
        self.assertEqual(pending[0]["extreme_low"], 95.0)

    def test_resolves_horizon_and_logs_mfe_mae(self):
        import setup_disagreement_observer as sdo

        item = sdo.observe("TEST-USDT", "SHORT", _retest_df(), entry_price=100.2, volume_ratio=2.0)
        # backdate creation so the 5-minute horizon is already due
        pending = sdo._load_pending()
        pending[0]["created_at"] = (datetime.now(UTC) - timedelta(minutes=10)).replace(tzinfo=None).isoformat() + "Z"
        sdo._save_pending(pending)

        sl = item["setup"]["sl"]
        entry = item["reference_price"]
        risk = abs(entry - sl)
        favorable_price = entry + risk * 2  # LONG setup, 2R favorable move

        result = sdo.resolve_due({"TEST-USDT": favorable_price})
        self.assertEqual(result["resolved"], 1)

        log = sdo._load_log()
        self.assertEqual(len(log), 1)
        self.assertAlmostEqual(log[0]["mfe_R"], 2.0, places=2)
        self.assertEqual(log[0]["horizon_minutes"], 5)
        self.assertEqual(log[0]["matrix_key"], "OLD_SHORT_SETUP_LONG")

        # the 5m horizon should be consumed, others (15/30/60) remain pending
        remaining = sdo._load_pending()
        self.assertEqual(len(remaining), 1)
        self.assertNotIn(5, remaining[0]["pending_horizons"])

    def test_expires_after_grace_period_with_no_price(self):
        import setup_disagreement_observer as sdo

        sdo.observe("TEST-USDT", "SHORT", _retest_df(), entry_price=100.2, volume_ratio=2.0)
        pending = sdo._load_pending()
        pending[0]["created_at"] = (datetime.now(UTC) - timedelta(minutes=500)).replace(tzinfo=None).isoformat() + "Z"
        sdo._save_pending(pending)

        result = sdo.resolve_due({})  # symbol never seen again
        self.assertGreater(result["expired"], 0)


class ObserveCycleTests(IsolatedCwdTestCase):
    class _FakeClient:
        def __init__(self, candles):
            self.candles = candles

        def get_klines(self, symbol, timeframe, limit):
            return self.candles

    def _fake_candles(self, n=60):
        # a flat series that resolves to NO_SETUP - just verifying the
        # fetch+observe wiring doesn't blow up, not testing detection logic
        # here (that's setup_engine's own test suite).
        return [
            {"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0, "volume": 10.0, "time": i}
            for i in range(n)
        ]

    def test_observe_cycle_skips_coins_without_entry(self):
        import setup_disagreement_observer as sdo

        client = self._FakeClient(self._fake_candles())
        coins = [{"symbol": "TEST-USDT", "signal": "LONG"}]  # no "entry" key

        result = sdo.observe_cycle(coins, client)
        self.assertEqual(result["observed_this_cycle"], 0)
        self.assertEqual(result["setups"], {})

    def test_observe_cycle_handles_fetch_failure_gracefully(self):
        import setup_disagreement_observer as sdo

        class BrokenClient:
            def get_klines(self, symbol, timeframe, limit):
                raise RuntimeError("boom")

        coins = [{"symbol": "TEST-USDT", "signal": "LONG", "entry": 100.0}]
        result = sdo.observe_cycle(coins, BrokenClient())
        self.assertEqual(result["observed_this_cycle"], 0)
        self.assertEqual(result["setups"], {})

    def test_observe_cycle_returns_setups_cache_keyed_by_symbol(self):
        """2026-08-28: the confluence gate's cache-reuse contract - observe_cycle's
        "setups" key must map every symbol it actually fetched df for, including
        a None entry for a symbol with no setup found."""
        import setup_disagreement_observer as sdo

        # this candle series resolves to NO_SETUP (flat) - just verifying the
        # cache records the None, same as test_setup_cache_records_none_when_no_setup_found.
        client = self._FakeClient(self._fake_candles())
        coins = [{"symbol": "FLAT-USDT", "signal": "LONG", "entry": 100.0}]

        result = sdo.observe_cycle(coins, client)
        self.assertIn("FLAT-USDT", result["setups"])
        self.assertIsNone(result["setups"]["FLAT-USDT"])


class SummarizeMatrixTests(IsolatedCwdTestCase):
    def test_summarizes_only_longest_horizon_rows(self):
        import setup_disagreement_observer as sdo

        log = [
            {"matrix_key": "OLD_SHORT_SETUP_LONG", "horizon_minutes": 5, "mfe_R": 1.0, "mae_R": 0.2},
            {"matrix_key": "OLD_SHORT_SETUP_LONG", "horizon_minutes": 60, "mfe_R": 2.0, "mae_R": 0.3},
            {"matrix_key": "OLD_SHORT_SETUP_LONG", "horizon_minutes": 60, "mfe_R": -0.5, "mae_R": 1.0},
        ]
        sdo._save_log(log)

        summary = sdo.summarize_matrix(min_n=1)
        row = summary["OLD_SHORT_SETUP_LONG"]
        self.assertEqual(row["n"], 2)  # only the two horizon=60 rows
        self.assertAlmostEqual(row["win_rate"], 50.0)  # mfe>mae once out of two
        self.assertAlmostEqual(row["avg_mfe_R"], 0.75)
        self.assertAlmostEqual(row["avg_mae_R"], 0.65)


if __name__ == "__main__":
    import unittest
    unittest.main()
