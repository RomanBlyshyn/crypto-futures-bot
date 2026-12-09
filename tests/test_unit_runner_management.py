from unittest.mock import patch

from tests.testutil import IsolatedCwdTestCase


class RefreshRunnerIndicatorSnapshotTests(IsolatedCwdTestCase):
    def _seed_trade(self, symbol, last_check_at=0.0, snapshot=None):
        import trade_manager as tm

        tm.add_active_trade(symbol, {
            "symbol": symbol,
            "meta": {"runner": {"momentum": {"last_check_at": last_check_at, "snapshot": snapshot}}},
        })
        return tm.get_active_trade(symbol)

    def test_fetches_and_caches_fresh_snapshot_when_stale(self):
        import main

        trade = self._seed_trade("RUN-USDT", last_check_at=0.0, snapshot=None)
        fake_analysis = {"price": 101.0, "atr_raw": 1.5, "rsi": 55.0, "macd_hist": 0.2, "ema20": 100.0, "volume_ratio": 1.1}
        with patch("scanner.gather_coin_analysis", return_value=(object(), fake_analysis)):
            snapshot = main._refresh_runner_indicator_snapshot(None, "RUN-USDT", trade)

        self.assertEqual(snapshot["price"], 101.0)

        import trade_manager as tm
        persisted = tm.get_active_trade("RUN-USDT")
        self.assertEqual(persisted["meta"]["runner"]["momentum"]["snapshot"]["price"], 101.0)

    def test_does_not_refetch_within_throttle_window(self):
        import main
        import time

        cached = {"price": 99.0}
        trade = self._seed_trade("RUN2-USDT", last_check_at=time.time(), snapshot=cached)

        with patch("scanner.gather_coin_analysis") as mock_gather:
            snapshot = main._refresh_runner_indicator_snapshot(None, "RUN2-USDT", trade)

        mock_gather.assert_not_called()
        self.assertEqual(snapshot, cached)

    def test_fetch_failure_returns_stale_cached_snapshot(self):
        import main

        cached = {"price": 97.0}
        trade = self._seed_trade("RUN3-USDT", last_check_at=0.0, snapshot=cached)

        with patch("scanner.gather_coin_analysis", side_effect=Exception("boom")):
            snapshot = main._refresh_runner_indicator_snapshot(None, "RUN3-USDT", trade)

        self.assertEqual(snapshot, cached)


class IsSaneRunnerPriceTests(IsolatedCwdTestCase):
    """Regression coverage for two real incidents ~2 seconds apart (a brief BingX-side
    data glitch affecting multiple symbols): BANK-USDT's klines reported a close ~9x
    its real price (0.04182 -> 0.38383, fake +$1865 demo profit), and COTI-USDT's
    reported one ~49% off (0.014938 -> 0.007625, fake +$111) - both trusted with zero
    validation. The 49% case is why the threshold is 20%, not the originally-chosen
    50% (which would NOT have caught it)."""

    def test_normal_move_is_sane(self):
        import main

        self.assertTrue(main._is_sane_runner_price(reference_price=0.04182, candidate_price=0.04232))

    def test_the_actual_bank_usdt_incident_price_is_rejected(self):
        import main

        self.assertFalse(main._is_sane_runner_price(reference_price=0.04182, candidate_price=0.38383))

    def test_the_actual_coti_usdt_incident_price_is_rejected(self):
        import main

        self.assertFalse(main._is_sane_runner_price(reference_price=0.014938, candidate_price=0.007625))

    def test_zero_or_negative_inputs_are_never_sane(self):
        import main

        self.assertFalse(main._is_sane_runner_price(reference_price=0.0, candidate_price=100.0))
        self.assertFalse(main._is_sane_runner_price(reference_price=100.0, candidate_price=0.0))

    def test_boundary_is_inclusive(self):
        import main
        from config import RUNNER_EXIT_PRICE_SANITY_MAX_DEVIATION_PCT

        entry = 100.0
        at_boundary = entry * (1 + RUNNER_EXIT_PRICE_SANITY_MAX_DEVIATION_PCT / 100.0)
        just_over = entry * (1 + (RUNNER_EXIT_PRICE_SANITY_MAX_DEVIATION_PCT + 1) / 100.0)
        self.assertTrue(main._is_sane_runner_price(entry, at_boundary))
        self.assertFalse(main._is_sane_runner_price(entry, just_over))

    def test_explicit_tolerance_overrides_the_config_default(self):
        import main

        # 15% deviation would pass the wide 20% default but must fail a tighter 8% bound
        # (the klines-vs-ticker cross-check uses this tighter bound explicitly).
        self.assertTrue(main._is_sane_runner_price(100.0, 115.0))
        self.assertFalse(main._is_sane_runner_price(100.0, 115.0, max_deviation_pct=8.0))


class RunnerPriceSanityToleranceTests(IsolatedCwdTestCase):
    """2026-08-08: the flat 20% cap above correctly caught BANK/COTI but also
    discarded a genuine large pump on a volatile coin held for a while
    (TUT-USDT: entry 0.058, real ticker ~0.070 several hours later, ~20.6%,
    chart-confirmed real move). _runner_price_sanity_tolerance_pct scales the
    allowed deviation by ATR% and sqrt(hours held), floored/ceilinged so the
    original incidents are still caught."""

    def test_missing_atr_or_hours_returns_the_floor(self):
        import main
        from config import RUNNER_EXIT_PRICE_SANITY_MIN_DEVIATION_PCT

        self.assertEqual(main._runner_price_sanity_tolerance_pct(0.0, 10.0), RUNNER_EXIT_PRICE_SANITY_MIN_DEVIATION_PCT)
        self.assertEqual(main._runner_price_sanity_tolerance_pct(3.0, 0.0), RUNNER_EXIT_PRICE_SANITY_MIN_DEVIATION_PCT)

    def test_the_actual_tut_usdt_scenario_is_now_accepted(self):
        """entry 0.05804, real ticker ~0.070 (~20.6% deviation) - the old flat 20%
        cap rejected this; a coin volatile/held long enough to explain the move
        must now be accepted."""
        import main

        deviation_pct = abs(0.070 - 0.05804) / 0.05804 * 100.0
        tolerance = main._runner_price_sanity_tolerance_pct(atr_percent=3.0, hours_held=15.0)
        self.assertGreater(tolerance, deviation_pct)
        self.assertTrue(main._is_sane_runner_price(0.05804, 0.070, tolerance))

    def test_never_below_the_floor_even_for_tiny_atr_or_short_hold(self):
        import main
        from config import RUNNER_EXIT_PRICE_SANITY_MIN_DEVIATION_PCT

        self.assertEqual(main._runner_price_sanity_tolerance_pct(0.1, 0.1), RUNNER_EXIT_PRICE_SANITY_MIN_DEVIATION_PCT)

    def test_capped_at_the_ceiling_for_extreme_inputs(self):
        import main
        from config import RUNNER_EXIT_PRICE_SANITY_CEILING_PCT

        self.assertEqual(main._runner_price_sanity_tolerance_pct(atr_percent=50.0, hours_held=500.0), RUNNER_EXIT_PRICE_SANITY_CEILING_PCT)

    def test_missing_atr_still_loosens_with_enough_hold_time(self):
        """2026-08-08 follow-up: the real TUT-USDT position was opened before
        entry_snapshot existed (atr_percent permanently 0 for its whole
        lifetime) - the first version of this function floored it forever
        regardless of hours_held. A fallback ATR% now lets hold-time scaling
        still apply for trades missing this data."""
        import main
        from config import RUNNER_EXIT_PRICE_SANITY_MIN_DEVIATION_PCT

        short_hold = main._runner_price_sanity_tolerance_pct(atr_percent=0.0, hours_held=1.0)
        long_hold = main._runner_price_sanity_tolerance_pct(atr_percent=0.0, hours_held=24.0)

        self.assertEqual(short_hold, RUNNER_EXIT_PRICE_SANITY_MIN_DEVIATION_PCT)
        self.assertGreater(long_hold, RUNNER_EXIT_PRICE_SANITY_MIN_DEVIATION_PCT)

    def test_the_bank_usdt_incident_is_still_rejected_even_with_generous_inputs(self):
        """The ceiling (150%) stays well below BANK's ~817% single-tick glitch, so a
        generous but still-normal ATR/hold-time combination must not accidentally
        let it through."""
        import main

        tolerance = main._runner_price_sanity_tolerance_pct(atr_percent=5.0, hours_held=24.0)
        self.assertFalse(main._is_sane_runner_price(0.04182, 0.38383, tolerance))


class MaybeAlertImplausibleRunnerPriceTests(IsolatedCwdTestCase):
    """2026-08-20: the sanity-check circuit breaker (IsSaneRunnerPriceTests above)
    freezes runner management for as long as a ticker stays outside tolerance -
    real bad tick or real large move, the bot can't tell. Per the user's call:
    leave the breaker alone, surface it via a throttled Telegram nudge instead."""

    def _trade(self, symbol="RUN-USDT", entry_price=100.0, side="LONG", alerted_at=None):
        import trade_manager as tm

        meta = {"implausible_price_alert_at": alerted_at} if alerted_at is not None else {}
        trade = {"symbol": symbol, "side": side, "entry_price": entry_price, "meta": meta}
        tm.add_active_trade(symbol, trade)
        return tm.get_active_trade(symbol)

    def test_sends_alert_and_persists_timestamp_when_never_alerted(self):
        import main
        import trade_manager as tm

        trade = self._trade()
        with patch("main.send_message", return_value=True) as mock_send:
            main._maybe_alert_implausible_runner_price(
                "RUN-USDT", trade, entry_price=100.0, candidate_price=135.0, tolerance_pct=20.0,
            )

        mock_send.assert_called_once()
        text = mock_send.call_args[0][0]
        self.assertIn("RUN-USDT", text)
        self.assertIn("135.0", text)

        persisted = tm.get_active_trade("RUN-USDT")
        self.assertIsNotNone(persisted["meta"].get("implausible_price_alert_at"))

    def test_throttled_within_interval_does_not_resend(self):
        import main
        import time

        trade = self._trade(alerted_at=time.time())
        with patch("main.send_message", return_value=True) as mock_send:
            main._maybe_alert_implausible_runner_price(
                "RUN-USDT", trade, entry_price=100.0, candidate_price=135.0, tolerance_pct=20.0,
            )

        mock_send.assert_not_called()

    def test_resends_after_interval_elapsed(self):
        import main
        import time
        from config import IMPLAUSIBLE_RUNNER_PRICE_ALERT_INTERVAL_SECONDS

        stale = time.time() - IMPLAUSIBLE_RUNNER_PRICE_ALERT_INTERVAL_SECONDS - 1.0
        trade = self._trade(alerted_at=stale)
        with patch("main.send_message", return_value=True) as mock_send:
            main._maybe_alert_implausible_runner_price(
                "RUN-USDT", trade, entry_price=100.0, candidate_price=135.0, tolerance_pct=20.0,
            )

        mock_send.assert_called_once()

    def test_demo_flag_tags_the_message(self):
        import main

        trade = self._trade()
        with patch("main.send_message", return_value=True) as mock_send:
            main._maybe_alert_implausible_runner_price(
                "RUN-USDT", trade, entry_price=100.0, candidate_price=135.0, tolerance_pct=20.0,
                is_demo=True,
            )

        text = mock_send.call_args[0][0]
        self.assertIn("демо", text)

    def test_real_trade_message_has_no_demo_tag(self):
        import main

        trade = self._trade()
        with patch("main.send_message", return_value=True) as mock_send:
            main._maybe_alert_implausible_runner_price(
                "RUN-USDT", trade, entry_price=100.0, candidate_price=135.0, tolerance_pct=20.0,
            )

        text = mock_send.call_args[0][0]
        self.assertNotIn("демо", text)

    def test_does_not_persist_timestamp_when_send_fails(self):
        import main
        import trade_manager as tm

        trade = self._trade()
        with patch("main.send_message", return_value=False):
            main._maybe_alert_implausible_runner_price(
                "RUN-USDT", trade, entry_price=100.0, candidate_price=135.0, tolerance_pct=20.0,
            )

        persisted = tm.get_active_trade("RUN-USDT")
        self.assertIsNone(persisted["meta"].get("implausible_price_alert_at"))

    def test_uses_custom_update_trade_fn_when_provided(self):
        """demo_engine passes demo_trade_manager.update_trade so the alert timestamp
        persists to the demo store, not the real trade_manager one."""
        import main

        trade = self._trade()
        captured = {}

        def fake_update_trade(symbol, updates):
            captured["symbol"] = symbol
            captured["updates"] = updates
            return {}

        with patch("main.send_message", return_value=True):
            main._maybe_alert_implausible_runner_price(
                "RUN-USDT", trade, entry_price=100.0, candidate_price=135.0, tolerance_pct=20.0,
                update_trade_fn=fake_update_trade,
            )

        self.assertEqual(captured["symbol"], "RUN-USDT")
        self.assertIn("implausible_price_alert_at", captured["updates"]["meta"])


class ComputeTrailingStopPriceTests(IsolatedCwdTestCase):
    def test_long_trails_below_extreme_by_atr_multiple(self):
        import main

        stop = main._compute_trailing_stop_price("LONG", extreme_price=110.0, atr=2.0)
        # TRAIL_ATR_MULTIPLIER=1.8 -> 110 - 1.8*2 = 106.4
        self.assertAlmostEqual(stop, 106.4, places=4)

    def test_short_trails_above_extreme_by_atr_multiple(self):
        import main

        stop = main._compute_trailing_stop_price("SHORT", extreme_price=90.0, atr=2.0)
        self.assertAlmostEqual(stop, 93.6, places=4)

    def test_invalid_inputs_return_none(self):
        import main

        self.assertIsNone(main._compute_trailing_stop_price("LONG", extreme_price=0.0, atr=2.0))
        self.assertIsNone(main._compute_trailing_stop_price("LONG", extreme_price=100.0, atr=0.0))


class IsMoreFavorableStopTests(IsolatedCwdTestCase):
    def test_long_ratchet_only_moves_up(self):
        import main

        # Candidate improves the LONG stop by more than the min step -> favorable.
        self.assertTrue(main._is_more_favorable_stop("LONG", candidate=101.0, current=100.0, entry_price=100.0))
        # Candidate is worse (lower) -> never favorable, ratchet must not loosen.
        self.assertFalse(main._is_more_favorable_stop("LONG", candidate=99.0, current=100.0, entry_price=100.0))

    def test_short_ratchet_only_moves_down(self):
        import main

        self.assertTrue(main._is_more_favorable_stop("SHORT", candidate=99.0, current=100.0, entry_price=100.0))
        self.assertFalse(main._is_more_favorable_stop("SHORT", candidate=101.0, current=100.0, entry_price=100.0))

    def test_tiny_improvement_below_min_step_is_not_favorable(self):
        import main

        # min_step = 100 * 0.05% = 0.05; an improvement of 0.01 shouldn't count.
        self.assertFalse(main._is_more_favorable_stop("LONG", candidate=100.01, current=100.0, entry_price=100.0))

    def test_no_current_stop_is_always_favorable(self):
        import main

        self.assertTrue(main._is_more_favorable_stop("LONG", candidate=100.0, current=None, entry_price=100.0))


class MomentumLostTests(IsolatedCwdTestCase):
    def _snapshot(self, **overrides):
        base = {
            "price": 105.0,
            "rsi": 60.0,
            "macd_hist": 0.5,
            "ema20": 102.0,
            "volume_ratio": 1.2,
        }
        base.update(overrides)
        return base

    def test_no_condition_fires_returns_none(self):
        import main

        self.assertIsNone(main._momentum_lost("LONG", self._snapshot()))

    def test_macd_reversal_triggers_for_long(self):
        import main

        reason = main._momentum_lost("LONG", self._snapshot(macd_hist=-0.1))
        self.assertEqual(reason, "momentum_exit_macd")

    def test_macd_reversal_triggers_for_short(self):
        import main

        snapshot = self._snapshot(macd_hist=0.1, rsi=40.0, price=95.0, ema20=98.0)
        reason = main._momentum_lost("SHORT", snapshot)
        self.assertEqual(reason, "momentum_exit_macd")

    def test_rsi_drop_through_triggers_for_long(self):
        import main

        reason = main._momentum_lost("LONG", self._snapshot(rsi=40.0))
        self.assertEqual(reason, "momentum_exit_rsi")

    def test_rsi_rise_through_triggers_for_short(self):
        import main

        snapshot = self._snapshot(macd_hist=-0.1, rsi=60.0, price=95.0, ema20=98.0)
        reason = main._momentum_lost("SHORT", snapshot)
        self.assertEqual(reason, "momentum_exit_rsi")

    def test_volume_collapse_triggers(self):
        import main

        reason = main._momentum_lost("LONG", self._snapshot(volume_ratio=0.3))
        self.assertEqual(reason, "momentum_exit_volume")

    def test_ema20_break_triggers_for_long(self):
        import main

        reason = main._momentum_lost("LONG", self._snapshot(price=100.0, ema20=102.0))
        self.assertEqual(reason, "momentum_exit_ema20")

    def test_ema20_break_triggers_for_short(self):
        import main

        snapshot = self._snapshot(macd_hist=-0.1, rsi=40.0, price=104.0, ema20=102.0)
        reason = main._momentum_lost("SHORT", snapshot)
        self.assertEqual(reason, "momentum_exit_ema20")


class OnScanProgressExclusionTests(IsolatedCwdTestCase):
    def test_manage_runner_exits_is_never_called_from_on_scan_progress(self):
        """manage_runner_exits' momentum leg does a full klines fetch per symbol - the
        same cost class demo_engine.check_demo_positions was already excluded from
        main()'s on_scan_progress callback to avoid a scan-speed regression. Regression
        guard: parse the nested on_scan_progress function's own source block (by
        indentation) and assert manage_runner_exits never appears inside it."""
        import inspect
        import main

        source_lines = inspect.getsource(main.main).splitlines()
        start_idx = next(i for i, line in enumerate(source_lines) if "def on_scan_progress" in line)
        def_indent = len(source_lines[start_idx]) - len(source_lines[start_idx].lstrip())

        block_lines = [source_lines[start_idx]]
        for line in source_lines[start_idx + 1:]:
            if line.strip() == "":
                block_lines.append(line)
                continue
            indent = len(line) - len(line.lstrip())
            if indent <= def_indent:
                break
            block_lines.append(line)
        block = "\n".join(block_lines)

        # Sanity check we actually captured the nested function's real body, not an
        # empty/truncated slice - it should still contain the calls known to run there.
        self.assertIn("process_callback_updates", block)

        self.assertNotIn("manage_runner_exits", block)

        # 2026-08-22: _manage_active_trades (incl. manage_auto_breakeven's per-open-
        # trade get_open_orders call) was itself removed from on_scan_progress - its
        # aggregate cost scales with open-trade count and a single degraded BingX
        # response could fully stall scan progress for many minutes per pass
        # (live-confirmed: 8 open trades, 40+ minutes of zero scan progress). It
        # already runs once right after every scan and continuously during the idle
        # wait between scans, matching the same exclusion already applied to demo.
        self.assertNotIn("_manage_active_trades", block)


if __name__ == "__main__":
    import unittest
    unittest.main()
