import contextlib
import io

from tests.testutil import IsolatedCwdTestCase


def _row(outcome, **fields):
    row = {
        "strategy_id": None, "market_regime": None, "ema_trend": None,
        "rsi": None, "volume_ratio": None, "atr_percent": None,
        "distance_to_ema20_pct": None, "range_position_pct": None,
        "outcome": outcome,
    }
    row.update(fields)
    return row


def _seed_profile(symbol, entry_outcomes):
    import coin_memory as cm

    profile = cm._default_symbol_profile(symbol)
    profile["entry_outcomes"] = entry_outcomes
    cm.save_symbol_profile(profile)


class CategoricalBreakdownTests(IsolatedCwdTestCase):
    def test_group_meeting_minimum_sample_size_is_reported_and_smaller_group_excluded(self):
        import coin_memory as cm
        import pattern_report as pr

        group_a = [
            _row("win" if i < 8 else "loss", strategy_id="A", market_regime="TREND_UP", ema_trend="BULL")
            for i in range(10)
        ]
        group_b = [
            _row("win", strategy_id="B", market_regime="RANGE", ema_trend="SIDE")
            for _ in range(5)
        ]
        _seed_profile("AAA-USDT", group_a)
        _seed_profile("BBB-USDT", group_b)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            result = pr.run()
        output = buf.getvalue()

        self.assertEqual(result["total"], 15)
        # group_a: 8/10 wins, group_b: 5/5 wins - overall pools both even though
        # group_b is too small to appear in the per-group breakdown below.
        self.assertAlmostEqual(result["overall_win_rate"], 13 / 15 * 100.0, places=2)
        self.assertIn("A + TREND_UP + BULL", output)
        self.assertNotIn("B + RANGE + SIDE", output)

    def test_no_group_meets_threshold_prints_placeholder(self):
        import pattern_report as pr

        _seed_profile("SMALL-USDT", [_row("win", strategy_id="X", market_regime="TREND_UP", ema_trend="BULL")])

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            pr.run()
        output = buf.getvalue()

        self.assertIn("no group yet has >= minimum sample size", output)


class NumericLiftTableTests(IsolatedCwdTestCase):
    def test_tercile_buckets_computed_only_with_enough_samples(self):
        import pattern_report as pr

        # 30 rows: low rsi third all losses, high rsi third all wins - clean
        # separation so lift sign is unambiguous.
        rows = []
        for i in range(30):
            rsi = float(i)
            outcome = "loss" if i < 10 else ("win" if i >= 20 else ("win" if i % 2 == 0 else "loss"))
            rows.append(_row(outcome, rsi=rsi))
        _seed_profile("NUM-USDT", rows)

        result = pr.run()
        labels = [label for label, _, _, _ in result["lifts"]]
        self.assertTrue(any(label.startswith("rsi > ") for label in labels))
        self.assertTrue(any(label.startswith("rsi <= ") for label in labels))

        high_bucket = next(t for t in result["lifts"] if t[0].startswith("rsi > "))
        low_bucket = next(t for t in result["lifts"] if t[0].startswith("rsi <= "))
        self.assertEqual(high_bucket[2], 100.0)  # all wins
        self.assertEqual(low_bucket[2], 0.0)  # all losses
        self.assertGreater(high_bucket[3], 0)  # positive lift vs baseline
        self.assertLess(low_bucket[3], 0)  # negative lift vs baseline

    def test_below_tercile_threshold_produces_no_numeric_buckets(self):
        import pattern_report as pr

        rows = [_row("win", rsi=float(i)) for i in range(10)]
        _seed_profile("TINY-USDT", rows)

        result = pr.run()
        rsi_labels = [label for label, _, _, _ in result["lifts"] if "rsi" in label]
        self.assertEqual(rsi_labels, [])


class InsufficientDataBannerTests(IsolatedCwdTestCase):
    def test_banner_shown_below_reliable_threshold(self):
        import pattern_report as pr

        _seed_profile("FEW-USDT", [_row("win") for _ in range(5)])

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            pr.run()
        output = buf.getvalue()

        self.assertIn("[!] Insufficient data", output)


if __name__ == "__main__":
    import unittest
    unittest.main()
