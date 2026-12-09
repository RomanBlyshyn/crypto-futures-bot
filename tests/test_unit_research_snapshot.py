from datetime import datetime, timedelta

from tests.testutil import IsolatedCwdTestCase


def _iso(dt):
    return dt.replace(microsecond=0).isoformat() + "Z"


class BuildSymbolSnapshotTests(IsolatedCwdTestCase):
    def test_extracts_expected_fields_from_coin_dict(self):
        import research_snapshot as rs

        coin = {
            "symbol": "BTC-USDT",
            "price": 65000.0,
            "rsi": 55.0,
            "macd_hist": 1.2,
            "volume_ratio": 1.8,
            "atr_percent": 1.1,
            "ema_trend": "BULL",
            "market_regime": "TREND_UP",
            "breakout_up": True,
            "breakout_down": False,
        }
        snap = rs.build_symbol_snapshot(coin)
        self.assertEqual(snap["symbol"], "BTC-USDT")
        self.assertEqual(snap["price"], 65000.0)
        self.assertEqual(snap["ema_trend"], "BULL")
        self.assertTrue(snap["breakout_up"])
        self.assertFalse(snap["breakout_down"])
        self.assertIn("ts", snap)

    def test_falls_back_to_entry_when_price_missing(self):
        import research_snapshot as rs

        snap = rs.build_symbol_snapshot({"symbol": "X-USDT", "entry": 12.5})
        self.assertEqual(snap["price"], 12.5)


class SnapshotHistoryTests(IsolatedCwdTestCase):
    def test_unseen_symbol_has_empty_history(self):
        import research_snapshot as rs

        self.assertEqual(rs.load_history("NEW-USDT"), [])

    def test_record_snapshot_persists_and_appends(self):
        import research_snapshot as rs

        rs.record_snapshot("BTC-USDT", {"ts": "2026-08-10T10:00:00Z", "price": 100.0})
        rs.record_snapshot("BTC-USDT", {"ts": "2026-08-10T10:05:00Z", "price": 101.0})
        history = rs.load_history("BTC-USDT")
        self.assertEqual(len(history), 2)
        self.assertEqual(history[-1]["price"], 101.0)

    def test_history_bounded_at_max(self):
        import research_snapshot as rs

        for i in range(rs.SNAPSHOT_HISTORY_MAX + 20):
            rs.record_snapshot("BTC-USDT", {"ts": f"2026-08-10T10:{i:02d}:00Z", "price": float(i)})
        history = rs.load_history("BTC-USDT")
        self.assertEqual(len(history), rs.SNAPSHOT_HISTORY_MAX)
        self.assertEqual(history[-1]["price"], float(rs.SNAPSHOT_HISTORY_MAX + 19))


class FindBaselineTests(IsolatedCwdTestCase):
    def test_finds_entry_at_least_lookback_minutes_old(self):
        import research_snapshot as rs

        now = datetime(2026, 8, 10, 12, 0, 0)
        history = [
            {"ts": _iso(now - timedelta(minutes=20)), "price": 90.0},
            {"ts": _iso(now - timedelta(minutes=16)), "price": 95.0},
            {"ts": _iso(now - timedelta(minutes=5)), "price": 99.0},
        ]
        baseline = rs._find_baseline(history, lookback_minutes=15, now=now)
        self.assertEqual(baseline["price"], 95.0)

    def test_returns_none_when_history_too_short(self):
        import research_snapshot as rs

        now = datetime(2026, 8, 10, 12, 0, 0)
        history = [{"ts": _iso(now - timedelta(minutes=2)), "price": 99.0}]
        self.assertIsNone(rs._find_baseline(history, lookback_minutes=15, now=now))


class DetectEventsTests(IsolatedCwdTestCase):
    def _snapshot(self, **overrides):
        base = {"ts": "2026-08-10T12:15:00Z", "price": 100.0, "volume_ratio": 1.0,
                "breakout_up": False, "breakout_down": False,
                "fake_breakout_up": False, "fake_breakout_down": False}
        base.update(overrides)
        return base

    def test_detects_large_upward_move(self):
        import research_snapshot as rs

        history = [{"ts": "2026-08-10T12:00:00Z", "price": 100.0}]
        snap = self._snapshot(price=121.0)
        events = rs.detect_events(snap, history)
        self.assertIn("move_20pct_up", events)
        self.assertNotIn("move_10pct_up", events)

    def test_detects_medium_downward_move(self):
        import research_snapshot as rs

        history = [{"ts": "2026-08-10T12:00:00Z", "price": 100.0}]
        snap = self._snapshot(price=89.0)
        events = rs.detect_events(snap, history)
        self.assertIn("move_10pct_down", events)

    def test_no_move_event_below_smallest_threshold(self):
        import research_snapshot as rs

        history = [{"ts": "2026-08-10T12:00:00Z", "price": 100.0}]
        snap = self._snapshot(price=101.0)
        events = rs.detect_events(snap, history)
        self.assertFalse([e for e in events if e.startswith("move_")])

    def test_volume_spike_detected(self):
        import research_snapshot as rs

        snap = self._snapshot(volume_ratio=3.0)
        events = rs.detect_events(snap, [])
        self.assertIn("volume_spike", events)

    def test_breakout_and_fake_breakout_flags_passthrough(self):
        import research_snapshot as rs

        snap = self._snapshot(breakout_up=True, fake_breakout_down=True)
        events = rs.detect_events(snap, [])
        self.assertIn("breakout_up", events)
        self.assertIn("fake_breakout_down", events)
        self.assertNotIn("breakout_down", events)

    def test_no_baseline_means_no_move_event_but_other_events_still_work(self):
        import research_snapshot as rs

        snap = self._snapshot(volume_ratio=5.0)
        events = rs.detect_events(snap, [])
        self.assertIn("volume_spike", events)
        self.assertFalse([e for e in events if e.startswith("move_")])


class CaptureMarketSnapshotTests(IsolatedCwdTestCase):
    def test_builds_btc_eth_snapshot_from_injected_scanner(self):
        import research_snapshot as rs

        class FakeScanner:
            def gather_coin_analysis(self, symbol, exchange_client=None):
                analysis = {
                    "BTC-USDT": {"price": 65000.0, "rsi": 50.0, "macd_hist": 0.1, "ema_trend": "BULL", "volume_ratio": 1.1},
                    "ETH-USDT": {"price": 3200.0, "rsi": 48.0, "macd_hist": -0.05, "ema_trend": "SIDE", "volume_ratio": 0.9},
                }[symbol]
                return None, analysis

        snap = rs.capture_market_snapshot(client=None, exchange_client_module=FakeScanner())
        self.assertEqual(snap["btc"]["price"], 65000.0)
        self.assertEqual(snap["eth"]["ema_trend"], "SIDE")
        self.assertIn("ts", snap)

    def test_symbol_fetch_failure_yields_none_not_a_crash(self):
        import research_snapshot as rs

        class FailingScanner:
            def gather_coin_analysis(self, symbol, exchange_client=None):
                raise RuntimeError("network down")

        snap = rs.capture_market_snapshot(client=None, exchange_client_module=FailingScanner())
        self.assertIsNone(snap["btc"])
        self.assertIsNone(snap["eth"])


if __name__ == "__main__":
    import unittest
    unittest.main()
