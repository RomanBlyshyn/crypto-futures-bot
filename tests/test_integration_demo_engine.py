from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from tests.testutil import IsolatedCwdTestCase


class FakeClient:
    def __init__(self, price):
        self.price = price

    def get_ticker(self, symbol):
        return {"price": self.price}


def _make_coin(symbol="TEST-USDT"):
    return {
        "symbol": symbol,
        "signal": "LONG",
        "entry": 100.0,
        "sl": 97.0,
        "tp1": None, "tp2": None, "tp3": None, "tp4": None,
        "confidence": 65,
        "rr": 3.0,
        "reason": "EMA Trend, Breakout",
    }


class InvertSideTests(IsolatedCwdTestCase):
    """2026-09-01: INVERT_DEMO_SIGNAL_ENABLED experiment - see config.py for the
    full rationale. Covers open_demo_trade's invert_side param directly (the
    core new logic); main.py's INVERT_DEMO_SIGNAL_ENABLED wiring only decides
    WHETHER invert_side=True gets passed (and never for breakout_shadow_manager),
    a two-line call-site change not worth a separate scan-cycle fixture."""

    def test_long_signal_inverted_opens_short_with_resided_sl_tp(self):
        import demo_engine as de
        import demo_trade_manager as dtm

        # _make_coin: LONG, entry=100.0, sl=97.0 -> 3% risk distance.
        self.assertTrue(de.open_demo_trade(_make_coin(), {}, FakeClient(100.0), invert_side=True))

        trade = dtm.get_active_trade("TEST-USDT")
        self.assertIsNotNone(trade)
        self.assertEqual(trade["side"], "SHORT")
        # Same 3% distance, re-sided ABOVE entry for a SHORT stop (not mirrored
        # from the original LONG's below-entry number).
        self.assertAlmostEqual(trade["stop_loss"], 103.0, places=2)
        # SHORT TP1/TP2 sit below entry (opposite of the original LONG's above-
        # entry targets) - proves TP was recomputed fresh for the inverted side,
        # not carried over from the LONG calculation.
        self.assertLess(trade["take_profits"]["tp1"], 100.0)
        self.assertLess(trade["take_profits"]["tp2"], 100.0)
        self.assertTrue(trade["meta"]["signal_reason"].startswith("[INVERTED] "))
        snapshot = trade["meta"]["entry_snapshot"]
        self.assertTrue(snapshot["inverted"])
        self.assertEqual(snapshot["original_signal"], "LONG")

    def test_short_signal_inverted_opens_long(self):
        import demo_engine as de
        import demo_trade_manager as dtm

        coin = _make_coin()
        coin.update({"signal": "SHORT", "sl": 103.0})  # SHORT: sl above entry
        self.assertTrue(de.open_demo_trade(coin, {}, FakeClient(100.0), invert_side=True))

        trade = dtm.get_active_trade("TEST-USDT")
        self.assertEqual(trade["side"], "LONG")
        self.assertAlmostEqual(trade["stop_loss"], 97.0, places=2)
        self.assertGreater(trade["take_profits"]["tp1"], 100.0)
        self.assertEqual(trade["meta"]["entry_snapshot"]["original_signal"], "SHORT")

    def test_invert_side_false_is_unaffected(self):
        """Default behavior (invert_side omitted) must be byte-for-byte the
        pre-09-01 behavior - regression guard against the new param accidentally
        changing the default path."""
        import demo_engine as de
        import demo_trade_manager as dtm

        self.assertTrue(de.open_demo_trade(_make_coin(), {}, FakeClient(100.0)))
        trade = dtm.get_active_trade("TEST-USDT")
        self.assertEqual(trade["side"], "LONG")
        self.assertAlmostEqual(trade["stop_loss"], 97.0, places=2)
        self.assertFalse(trade["meta"]["entry_snapshot"]["inverted"])
        self.assertFalse(trade["meta"]["signal_reason"].startswith("[INVERTED]"))

    def test_disagreement_gate_checks_original_side_not_inverted_side(self):
        """The 2026-08-17 DISAGREE gate must keep validating the ORIGINAL
        (confluence-confirmed) direction even when invert_side=True - if it
        instead validated the inverted side, setup_engine agreeing with the
        original direction would look like disagreement with the inverted one
        and block virtually every inverted open, defeating the experiment."""
        import demo_engine as de
        import demo_trade_manager as dtm

        # 2026-09-07: DEMO_CONFLUENCE_GATES_ENABLED must be True here so
        # _setup_engine_disagrees actually gets called - this test asserts
        # something about ITS call arguments, independent of that separate
        # observation-window flag (see config.py).
        with patch("demo_engine.DEMO_CONFLUENCE_GATES_ENABLED", True):
            with patch("demo_engine._setup_engine_disagrees") as mock_disagrees:
                mock_disagrees.return_value = False
                self.assertTrue(de.open_demo_trade(_make_coin(), {}, FakeClient(100.0), invert_side=True))
                # Called with "LONG" (the original signal) - not "SHORT" (execution_side).
                called_side = mock_disagrees.call_args[0][2]
                self.assertEqual(called_side, "LONG")

        trade = dtm.get_active_trade("TEST-USDT")
        self.assertEqual(trade["side"], "SHORT")


class OpenDemoTradeTests(IsolatedCwdTestCase):
    def test_sizing_matches_margin_percent_and_leverage(self):
        import demo_engine as de
        import demo_trade_manager as dtm
        from config import DEMO_MARGIN_PERCENT, DEMO_STARTING_BALANCE_USD

        ok = de.open_demo_trade(_make_coin(), {}, FakeClient(100.0))
        self.assertTrue(ok)

        trade = dtm.get_active_trade("TEST-USDT")
        self.assertIsNotNone(trade)
        # margin = starting balance * DEMO_MARGIN_PERCENT%; leverage = 25 (empty
        # symbol_limits -> falls back to DEFAULT_LEVERAGE=25, unclamped);
        # notional = margin * 25; qty = notional / 100
        margin = DEMO_STARTING_BALANCE_USD * (DEMO_MARGIN_PERCENT / 100.0)
        expected_qty = (margin * 25) / 100.0
        self.assertAlmostEqual(trade["quantity"], expected_qty, delta=0.05)
        self.assertEqual(trade["leverage"], 25)
        self.assertEqual(trade["meta"]["source"], "DEMO")
        self.assertIn("tp1", trade["meta"]["tp_plan"])

    def test_leverage_gets_clamped_to_symbol_max(self):
        import demo_engine as de
        import demo_trade_manager as dtm

        symbol_limits = {"TEST-USDT": {"max_leverage": 20}}
        self.assertTrue(de.open_demo_trade(_make_coin(), symbol_limits, FakeClient(100.0)))

        trade = dtm.get_active_trade("TEST-USDT")
        self.assertEqual(trade["leverage"], 20)

    def test_volatile_coin_gets_lower_computed_leverage_than_calm_coin(self):
        """2026-08-14 ТЗ v0.1 core hypothesis: leverage should flex DOWN for a
        coin whose REAL placed stop is wider, so margin-risk%% stays near the
        target instead of every symbol getting the same leverage regardless of
        its own volatility.

        2026-08-16: varies the actual sl price (what natural_stop_pct is now
        derived from - see demo_engine.py's bug-fix comment), not atr/
        volume_ratio - those used to feed a separate ATR-only estimate that
        could diverge from the real stop and is no longer what leverage is
        sized against."""
        import demo_engine as de
        import demo_trade_manager as dtm

        calm = _make_coin("CALM-USDT")
        calm.update({"sl": 97.0, "final_score": 65.0})  # 3% stop
        volatile = _make_coin("WILD-USDT")
        volatile.update({"sl": 92.0, "final_score": 65.0})  # 8% stop

        self.assertTrue(de.open_demo_trade(calm, {}, FakeClient(100.0)))
        self.assertTrue(de.open_demo_trade(volatile, {}, FakeClient(100.0)))

        calm_leverage = dtm.get_active_trade("CALM-USDT")["leverage"]
        volatile_leverage = dtm.get_active_trade("WILD-USDT")["leverage"]
        self.assertLess(volatile_leverage, calm_leverage)

    def test_leverage_clamp_shrinks_notional_instead_of_growing_margin(self):
        """2026-08-14 ТЗ §6 Variant A: margin is a fixed %% of balance regardless
        of which leverage a symbol lands on; notional/exposure flexes DOWN with
        a lower leverage instead of margin flexing UP to defend a fixed notional
        target (the old behavior this test used to assert)."""
        import demo_engine as de
        import demo_trade_manager as dtm
        from config import DEMO_MARGIN_PERCENT, DEMO_STARTING_BALANCE_USD

        symbol_limits = {"TEST-USDT": {"max_leverage": 20}}
        self.assertTrue(de.open_demo_trade(_make_coin(), symbol_limits, FakeClient(100.0)))

        trade = dtm.get_active_trade("TEST-USDT")
        # margin = starting balance * DEMO_MARGIN_PERCENT% (fixed, unaffected by
        # the leverage clamp); notional = margin * 20; qty = notional / 100.
        expected_margin = DEMO_STARTING_BALANCE_USD * (DEMO_MARGIN_PERCENT / 100.0)
        expected_qty = (expected_margin * 20) / 100.0
        self.assertAlmostEqual(trade["margin"], expected_margin, delta=0.05)
        self.assertAlmostEqual(trade["quantity"], expected_qty, delta=0.05)

    def test_max_open_positions_cap_blocks_further_opens(self):
        import demo_engine as de
        from config import DEMO_MAX_OPEN_POSITIONS

        for i in range(DEMO_MAX_OPEN_POSITIONS):
            self.assertTrue(de.open_demo_trade(_make_coin(f"SYM{i}-USDT"), {}, FakeClient(100.0)))

        self.assertFalse(de.open_demo_trade(_make_coin("ONE-TOO-MANY-USDT"), {}, FakeClient(100.0)))

    def test_second_open_for_same_symbol_is_blocked(self):
        import demo_engine as de

        self.assertTrue(de.open_demo_trade(_make_coin(), {}, FakeClient(100.0)))
        self.assertFalse(de.open_demo_trade(_make_coin(), {}, FakeClient(100.0)))

    def test_reopen_blocked_within_cooldown_after_sl_hit(self):
        """2026-08-13: found via a live user report - the same symbol used to
        get reopened seconds after stopping out (ACU-USDT 3x in a row, 787s/
        1088s apart), each with fresh margin. See main.symbol_in_sl_cooldown."""
        import demo_engine as de
        import demo_trade_manager as dtm
        from datetime import UTC, datetime

        recent_close_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        dtm.append_trade_log({
            "event": "close", "symbol": "TEST-USDT", "reason": "sl_hit",
            "timestamp": recent_close_iso,
        })

        result = de.open_demo_trade(_make_coin(), {}, FakeClient(100.0))
        self.assertFalse(result)

    def test_disabled_via_config_returns_false(self):
        import demo_engine as de

        with patch.object(de, "DEMO_TRADING_ENABLED", False):
            result = de.open_demo_trade(_make_coin(), {}, FakeClient(100.0))
        self.assertFalse(result)

    def test_seeds_virtual_balance_at_fixed_starting_amount_once(self):
        import demo_engine as de
        import demo_trade_manager as dtm
        from config import DEMO_MARGIN_PERCENT, DEMO_STARTING_BALANCE_USD, DEMO_TAKER_FEE_PCT

        de.open_demo_trade(_make_coin(), {}, FakeClient(100.0))
        # Seeded at the starting balance, minus the entry fee on the opened notional
        # (margin = balance * DEMO_MARGIN_PERCENT%, notional = margin * 25x leverage).
        margin = DEMO_STARTING_BALANCE_USD * (DEMO_MARGIN_PERCENT / 100.0)
        notional = margin * 25
        expected_balance = DEMO_STARTING_BALANCE_USD - notional * (DEMO_TAKER_FEE_PCT / 100.0)
        self.assertAlmostEqual(dtm.get_virtual_balance(9999.0), expected_balance, delta=0.01)

    def test_open_records_entry_snapshot_for_entry_quality_phase1(self):
        """2026-08-08 entry-quality Phase 1: mirrors the same capture in
        main.execute_open_action."""
        import demo_engine as de
        import demo_trade_manager as dtm

        coin = _make_coin()
        coin.update({
            "strategy_id": "momentum", "market_regime": "RANGE", "ema_trend": "SIDE",
            "rsi": 48.0, "macd_hist": -0.1, "volume_ratio": 0.9, "atr": 1.5,
            # 2026-08-08 Positive Pattern Learning slice - widened entry_snapshot fields.
            "final_score": 65.0, "confidence": 70, "trust_score": 55,
            "manipulation_risk": 15, "body_to_range": 0.5, "wick_to_range": 0.4,
            "distance_to_ema20_pct": -0.8, "range_position_pct": 30.0,
        })
        self.assertTrue(de.open_demo_trade(coin, {}, FakeClient(100.0)))

        snapshot = dict(dtm.get_active_trade("TEST-USDT")["meta"]["entry_snapshot"])
        # 2026-08-14 ТЗ v0.1: risk_sizing_* fields are new (computed from
        # atr_percent=1.5/volume_ratio=0.9/final_score=65.0 above) - checked
        # separately below with assertAlmostEqual since they're float math, not
        # bundled into the exact-equality dict check.
        natural_stop_pct = snapshot.pop("risk_sizing_natural_stop_pct")
        target_risk_pct = snapshot.pop("risk_sizing_target_risk_pct")
        leverage = snapshot.pop("risk_sizing_leverage")

        self.assertEqual(snapshot, {
            "strategy_id": "momentum", "market_regime": "RANGE", "ema_trend": "SIDE",
            "rsi": 48.0, "macd_hist": -0.1, "volume_ratio": 0.9, "atr_percent": 1.5,
            "final_score": 65.0, "confidence": 70, "trust_score": 55,
            "manipulation_risk": 15, "body_to_range": 0.5, "wick_to_range": 0.4,
            "distance_to_ema20_pct": -0.8, "range_position_pct": 30.0,
            # 2026-08-28: no confluence check ran in this test (coin has no
            # "setup_confirmation" - that's set by main._coin_passes_confluence_gate
            # in the scan loop, not by open_demo_trade itself), so both are None.
            "setup_family": None, "structural_rr": None,
            # 2026-09-01: INVERT_DEMO_SIGNAL_ENABLED experiment fields - invert_side
            # defaults False in this call, so untouched/original signal ("LONG" per
            # _make_coin).
            "inverted": False, "original_signal": "LONG",
            # 2026-09-07: DEMO_CONFLUENCE_GATES_ENABLED bypass tag - coin here
            # never went through main.py's dispatch loop, so it's None.
            "gate_bypass_reason": None,
        })
        # 2026-08-16: natural_stop_pct now comes from the REAL placed stop
        # (entry=100.0, sl=97.0 from _make_coin) via
        # risk_sizing.natural_sl_distance_pct(entry, sl), not an ATR-only
        # estimate that could diverge from what's actually risked - see
        # demo_engine.py's 2026-08-16 bug-fix comment for why that divergence
        # was a real problem (a stop-out landing at ~3x its target risk%).
        self.assertAlmostEqual(natural_stop_pct, 3.0, places=2)
        # target_risk_pct: progress=(65-55)/(85-55)=0.3333 -> 35 + 0.3333*(70-35) = 46.67
        self.assertAlmostEqual(target_risk_pct, 46.67, places=1)
        # leverage = normalize_leverage(round_down(46.67/3.0=15.56), symbol_limits={}) = 15
        self.assertEqual(leverage, 15)

    def test_cost_gate_below_minimum_skips_open(self):
        """2026-08-08 cost-awareness gate: mirrors the same gate in
        main.execute_open_action. open_demo_trade's tp1 comes from
        main._build_rr_tp_prices(entry, sl) internally, not from coin["tp1"]
        directly (and MIN_SL_DISTANCE_PCT already keeps any realistic SL/TP1
        gap comfortably above the floor) - so this patches
        main.estimate_net_profit_at_target directly to isolate the gate's own
        skip/allow behavior from real sizing math. 2026-08-22: floor lowered
        from $1.0 to $0.10 (real trading's $100 start is 1/10th demo's $1000,
        so the same flat-dollar floor had become ~10x more restrictive on
        real purely from account-size mismatch) - mock value dropped below
        the new floor accordingly, still testing the same skip path."""
        import demo_engine as de
        import demo_trade_manager as dtm
        import main

        with patch.object(main, "estimate_net_profit_at_target", return_value=0.05):
            result = de.open_demo_trade(_make_coin(), {}, FakeClient(100.0))

        self.assertFalse(result)
        self.assertIsNone(dtm.get_active_trade("TEST-USDT"))

    def test_cost_gate_above_minimum_still_opens(self):
        import demo_engine as de
        import demo_trade_manager as dtm
        import main

        with patch.object(main, "estimate_net_profit_at_target", return_value=50.0):
            result = de.open_demo_trade(_make_coin(), {}, FakeClient(100.0))

        self.assertTrue(result)
        self.assertIsNotNone(dtm.get_active_trade("TEST-USDT"))

    def test_stale_scan_entry_no_longer_corrupts_rr(self):
        """2026-08-13: mirrors the same fix in main.execute_open_action - a
        forensic pass over 56 demo trades stopped out before TP1 found RR to
        TP1 as low as 0.10 despite TP1_RR (then 1.3, now 1.5), traced to SL/TP anchoring to the
        live ticker price while the journaled entry silently kept the older
        scan price whenever they differed by under the 3% stale-entry
        tolerance (routine, not an edge case). Now both anchor to the same
        live price."""
        import demo_engine as de
        import demo_trade_manager as dtm

        coin = _make_coin()
        coin["signal"] = "SHORT"
        coin["sl"] = 103.0  # scan-time sl, ~3 away from the scan entry (100)
        # Live ticker (102) has drifted ~2% from the scan entry (100) - adverse
        # for this SHORT, still under the 3% stale-entry cutoff.
        result = de.open_demo_trade(coin, {}, FakeClient(102.0))

        self.assertTrue(result)
        trade = dtm.get_active_trade("TEST-USDT")
        self.assertAlmostEqual(trade["entry_price"], 102.0, delta=0.01)

        risk = abs(trade["entry_price"] - trade["stop_loss"])
        reward = abs(trade["take_profits"]["tp1"] - trade["entry_price"])
        self.assertAlmostEqual(reward / risk, 1.5, delta=0.02)  # TP1_RR, restored


class CheckDemoPositionsTests(IsolatedCwdTestCase):
    def test_sl_hit_closes_position(self):
        import demo_engine as de
        import demo_trade_manager as dtm

        de.open_demo_trade(_make_coin(), {}, FakeClient(100.0))
        trade = dtm.get_active_trade("TEST-USDT")
        sl_price = trade["stop_loss"]

        de.check_demo_positions(FakeClient(sl_price - 0.5))

        self.assertIsNone(dtm.get_active_trade("TEST-USDT"))
        close_events = [e for e in dtm.load_trade_log() if e.get("event") == "close"]
        self.assertEqual(len(close_events), 1)
        self.assertEqual(close_events[0]["reason"], "sl_hit")

    def test_tp1_hit_partial_closes_and_moves_stop_to_breakeven(self):
        import demo_engine as de
        import demo_trade_manager as dtm

        de.open_demo_trade(_make_coin(), {}, FakeClient(100.0))
        trade = dtm.get_active_trade("TEST-USDT")
        tp1_price = trade["meta"]["tp_plan"]["tp1"]["price"]

        de.check_demo_positions(FakeClient(tp1_price + 0.5))

        trade_after = dtm.get_active_trade("TEST-USDT")
        self.assertIsNotNone(trade_after)
        self.assertTrue(trade_after["meta"]["tp_plan"]["tp1"]["executed"])
        self.assertTrue(trade_after["meta"]["be_moved"])
        self.assertAlmostEqual(trade_after["stop_loss"], trade["entry_price"], delta=0.5)

        partial_events = [e for e in dtm.load_trade_log() if e.get("event") == "partial_close"]
        self.assertEqual(len(partial_events), 1)

    def test_stale_and_stalled_regime_times_out(self):
        import demo_engine as de
        import demo_trade_manager as dtm

        de.open_demo_trade(_make_coin(), {}, FakeClient(100.0))
        old_opened_at = (datetime.now(UTC) - timedelta(hours=25.0)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        dtm.update_trade("TEST-USDT", {"opened_at": old_opened_at})

        range_snapshot = {
            "price": 100.2, "atr_raw": 1.0, "rsi": 50.0, "macd_hist": 0.0, "ema20": 100.1,
            "volume_ratio": 1.0, "market_regime": "RANGE",
        }
        with patch("scanner.gather_coin_analysis", return_value=(object(), range_snapshot)):
            de.check_demo_positions(FakeClient(100.2))

        self.assertIsNone(dtm.get_active_trade("TEST-USDT"))
        close_events = [e for e in dtm.load_trade_log() if e.get("event") == "close"]
        self.assertEqual(len(close_events), 1)
        self.assertEqual(close_events[0]["reason"], "timeout_exit")

    def test_stale_but_trending_favorably_does_not_time_out(self):
        import demo_engine as de
        import demo_trade_manager as dtm

        de.open_demo_trade(_make_coin(), {}, FakeClient(100.0))
        old_opened_at = (datetime.now(UTC) - timedelta(hours=10.0)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        dtm.update_trade("TEST-USDT", {"opened_at": old_opened_at})

        trend_up_snapshot = {
            "price": 101.0, "atr_raw": 1.0, "rsi": 58.0, "macd_hist": 0.3, "ema20": 100.5,
            "volume_ratio": 1.4, "market_regime": "TREND_UP",
        }
        with patch("scanner.gather_coin_analysis", return_value=(object(), trend_up_snapshot)):
            de.check_demo_positions(FakeClient(101.0))

        self.assertIsNotNone(dtm.get_active_trade("TEST-USDT"))
        close_events = [e for e in dtm.load_trade_log() if e.get("event") == "close"]
        self.assertEqual(len(close_events), 0)

    def test_runner_trailing_stop_hit_closes_with_specific_reason(self):
        import demo_engine as de
        import demo_trade_manager as dtm

        de.open_demo_trade(_make_coin(), {}, FakeClient(100.0))
        # TP1 fill + breakeven move.
        trade = dtm.get_active_trade("TEST-USDT")
        tp1_price = trade["meta"]["tp_plan"]["tp1"]["price"]
        de.check_demo_positions(FakeClient(tp1_price + 0.5))

        # Runner phase: no klines available (FakeClient has no get_klines) so the
        # momentum check fails open and the trailing stop stays at breakeven - a price
        # dropping back to/through that breakeven stop should close the runner.
        breakeven_stop = dtm.get_active_trade("TEST-USDT")["stop_loss"]
        de.check_demo_positions(FakeClient(breakeven_stop - 0.01))

        self.assertIsNone(dtm.get_active_trade("TEST-USDT"))
        close_events = [e for e in dtm.load_trade_log() if e.get("event") == "close"]
        self.assertEqual(len(close_events), 1)
        self.assertEqual(close_events[0]["reason"], "trailing_stop_hit")

    def test_single_runner_momentum_loss_reading_does_not_close_yet(self):
        """2026-08-11 RR-asymmetry hot-fix: mirrors main.py's confirmation-counter
        test - a lone bad reading right after TP1 must not close the runner by
        itself, see MOMENTUM_EXIT_CONFIRM_STRIKES's config.py comment."""
        import demo_engine as de
        import demo_trade_manager as dtm

        de.open_demo_trade(_make_coin(), {}, FakeClient(100.0))
        trade = dtm.get_active_trade("TEST-USDT")
        tp1_price = trade["meta"]["tp_plan"]["tp1"]["price"]
        de.check_demo_positions(FakeClient(tp1_price + 0.5))

        bad_snapshot = {"price": tp1_price + 1.0, "atr_raw": 1.0, "rsi": 40.0, "macd_hist": -0.2, "ema20": tp1_price, "volume_ratio": 1.0}
        with patch("scanner.gather_coin_analysis", return_value=(object(), bad_snapshot)):
            de.check_demo_positions(FakeClient(tp1_price + 1.0))

        trade = dtm.get_active_trade("TEST-USDT")
        self.assertIsNotNone(trade)
        self.assertEqual(trade["meta"]["runner"]["momentum_strikes"], 1)

    def test_runner_momentum_exit_closes_with_specific_reason_after_two_confirmations(self):
        import demo_engine as de
        import demo_trade_manager as dtm

        de.open_demo_trade(_make_coin(), {}, FakeClient(100.0))
        trade = dtm.get_active_trade("TEST-USDT")
        tp1_price = trade["meta"]["tp_plan"]["tp1"]["price"]
        de.check_demo_positions(FakeClient(tp1_price + 0.5))

        bad_snapshot = {"price": tp1_price + 1.0, "atr_raw": 1.0, "rsi": 40.0, "macd_hist": -0.2, "ema20": tp1_price, "volume_ratio": 1.0}
        with patch("scanner.gather_coin_analysis", return_value=(object(), bad_snapshot)):
            de.check_demo_positions(FakeClient(tp1_price + 1.0))  # strike 1

        trade = dtm.get_active_trade("TEST-USDT")
        trade["meta"]["runner"]["momentum"]["last_check_at"] = 0.0
        dtm.update_trade("TEST-USDT", {"meta": trade["meta"]})

        with patch("scanner.gather_coin_analysis", return_value=(object(), bad_snapshot)):
            de.check_demo_positions(FakeClient(tp1_price + 1.0))  # strike 2, confirmed

        self.assertIsNone(dtm.get_active_trade("TEST-USDT"))
        close_events = [e for e in dtm.load_trade_log() if e.get("event") == "close"]
        self.assertEqual(len(close_events), 1)
        self.assertTrue(close_events[0]["reason"].startswith("momentum_exit"))

    def test_runner_ratchets_trailing_stop_up_on_healthy_momentum(self):
        import demo_engine as de
        import demo_trade_manager as dtm

        de.open_demo_trade(_make_coin(), {}, FakeClient(100.0))
        trade = dtm.get_active_trade("TEST-USDT")
        tp1_price = trade["meta"]["tp_plan"]["tp1"]["price"]
        de.check_demo_positions(FakeClient(tp1_price + 0.5))
        breakeven_stop = dtm.get_active_trade("TEST-USDT")["stop_loss"]

        good_snapshot = {"price": tp1_price + 5.0, "atr_raw": 1.0, "rsi": 60.0, "macd_hist": 0.5, "ema20": tp1_price, "volume_ratio": 1.5}
        with patch("scanner.gather_coin_analysis", return_value=(object(), good_snapshot)):
            de.check_demo_positions(FakeClient(tp1_price + 5.0))

        trade_after = dtm.get_active_trade("TEST-USDT")
        self.assertGreater(trade_after["stop_loss"], breakeven_stop)
        self.assertTrue(trade_after["meta"]["runner"]["trailing"]["active"])

    def _open_with_setup_family(self, symbol, family):
        """2026-08-28 family-tiered exits test helper - fakes a confluence
        confirmation the way main._coin_passes_confluence_gate would tag it,
        without needing the real gate wired up in this test."""
        import demo_engine as de
        import demo_trade_manager as dtm

        coin = _make_coin(symbol)
        coin["setup_confirmation"] = {"direction": "LONG", "setup_family": family, "structural_rr": 2.0}
        de.open_demo_trade(coin, {}, FakeClient(100.0))
        trade = dtm.get_active_trade(symbol)
        self.assertEqual(trade["meta"]["entry_snapshot"]["setup_family"], family)
        return trade

    def _ratchet_to_extreme(self, symbol, tp1_price, extreme_price):
        """Fills TP1 (-> breakeven), then feeds one snapshot at extreme_price
        (atr_raw=1.0, fixed) so the resulting stop_loss can be checked against
        a precisely-computed expected trail distance. One symbol at a time -
        FakeClient.get_ticker ignores the symbol argument and returns the same
        price for whichever trade check_demo_positions is currently evaluating,
        so two still-open trades in one test would cross-contaminate."""
        import demo_engine as de
        import demo_trade_manager as dtm

        de.check_demo_positions(FakeClient(tp1_price + 0.5))  # TP1 fill -> breakeven
        snapshot = {"price": extreme_price, "atr_raw": 1.0, "rsi": 60.0, "macd_hist": 0.5, "ema20": tp1_price, "volume_ratio": 1.5}
        with patch("scanner.gather_coin_analysis", return_value=(object(), snapshot)):
            de.check_demo_positions(FakeClient(extreme_price))
        return dtm.get_active_trade(symbol)["stop_loss"]

    def test_family_tiered_exit_widens_trail_for_favored_family(self):
        """BREAKOUT_RETEST has FAMILY_TRAIL_ATR_MULTIPLIER_FACTOR=1.3 - the
        resulting stop must sit exactly TRAIL_ATR_MULTIPLIER*1.3*atr behind the
        extreme price, not the flat TRAIL_ATR_MULTIPLIER*1.0 baseline."""
        import main

        trade = self._open_with_setup_family("FAV-USDT", "BREAKOUT_RETEST")
        tp1_price = trade["meta"]["tp_plan"]["tp1"]["price"]
        extreme_price = tp1_price + 5.0

        stop = self._ratchet_to_extreme("FAV-USDT", tp1_price, extreme_price)

        expected = round(extreme_price - main.TRAIL_ATR_MULTIPLIER * main.FAMILY_TRAIL_ATR_MULTIPLIER_FACTOR["BREAKOUT_RETEST"] * 1.0, 6)
        self.assertAlmostEqual(stop, expected, places=4)
        self.assertLess(stop, extreme_price - main.TRAIL_ATR_MULTIPLIER * 1.0)  # wider than the flat baseline

    def test_family_tiered_exit_tightens_trail_for_compression_breakout(self):
        """COMPRESSION_BREAKOUT has factor=0.3 - a much tighter trail than the
        flat baseline, so the stop sits closer to the extreme price."""
        import main

        trade = self._open_with_setup_family("TIGHT-USDT", "COMPRESSION_BREAKOUT")
        tp1_price = trade["meta"]["tp_plan"]["tp1"]["price"]
        extreme_price = tp1_price + 5.0

        stop = self._ratchet_to_extreme("TIGHT-USDT", tp1_price, extreme_price)

        expected = round(extreme_price - main.TRAIL_ATR_MULTIPLIER * main.FAMILY_TRAIL_ATR_MULTIPLIER_FACTOR["COMPRESSION_BREAKOUT"] * 1.0, 6)
        self.assertAlmostEqual(stop, expected, places=4)
        self.assertGreater(stop, extreme_price - main.TRAIL_ATR_MULTIPLIER * 1.0)  # tighter than the flat baseline

    def test_family_tiered_exits_disabled_falls_back_to_flat_multiplier(self):
        """FAMILY_TIERED_EXITS_ENABLED=False must behave identically to an
        untagged/factor-1.0 trade even though this one is tagged BREAKOUT_RETEST."""
        import main

        trade = self._open_with_setup_family("DIS-USDT", "BREAKOUT_RETEST")
        tp1_price = trade["meta"]["tp_plan"]["tp1"]["price"]
        extreme_price = tp1_price + 5.0

        with patch.object(main, "FAMILY_TIERED_EXITS_ENABLED", False):
            stop = self._ratchet_to_extreme("DIS-USDT", tp1_price, extreme_price)

        expected = round(extreme_price - main.TRAIL_ATR_MULTIPLIER * 1.0, 6)
        self.assertAlmostEqual(stop, expected, places=4)

    def test_unlisted_family_falls_back_to_flat_multiplier(self):
        import main

        trade = self._open_with_setup_family("PLAIN-USDT", None)  # untagged
        tp1_price = trade["meta"]["tp_plan"]["tp1"]["price"]
        extreme_price = tp1_price + 5.0

        stop = self._ratchet_to_extreme("PLAIN-USDT", tp1_price, extreme_price)

        expected = round(extreme_price - main.TRAIL_ATR_MULTIPLIER * 1.0, 6)
        self.assertAlmostEqual(stop, expected, places=4)

    def test_bad_klines_glitch_does_not_close_or_move_stop(self):
        """Demo-side regression for the real BANK-USDT incident: a glitched snapshot
        price ~9x the entry must be discarded, not trusted for a momentum-exit close
        or a trailing-stop move."""
        import demo_engine as de
        import demo_trade_manager as dtm

        de.open_demo_trade(_make_coin(), {}, FakeClient(100.0))
        trade = dtm.get_active_trade("TEST-USDT")
        tp1_price = trade["meta"]["tp_plan"]["tp1"]["price"]
        de.check_demo_positions(FakeClient(tp1_price + 0.5))
        breakeven_stop = dtm.get_active_trade("TEST-USDT")["stop_loss"]

        glitched_snapshot = {
            "price": 900.0, "atr_raw": 1.0, "rsi": 40.0, "macd_hist": -0.2,
            "ema20": 890.0, "volume_ratio": 1.0,
        }
        with patch("scanner.gather_coin_analysis", return_value=(object(), glitched_snapshot)):
            de.check_demo_positions(FakeClient(tp1_price + 1.0))

        trade_after = dtm.get_active_trade("TEST-USDT")
        self.assertIsNotNone(trade_after)
        self.assertEqual(trade_after["stop_loss"], breakeven_stop)
        close_events = [e for e in dtm.load_trade_log() if e.get("event") == "close"]
        self.assertEqual(len(close_events), 0)

    def test_doom_stop_disabled_by_default_does_nothing(self):
        import demo_engine as de
        import demo_trade_manager as dtm

        coin = _make_coin()
        coin["sl"] = 85.0  # wide SL so the adverse move below doesn't also hit sl_hit
        de.open_demo_trade(coin, {}, FakeClient(100.0))
        old_opened_at = (datetime.now(UTC) - timedelta(hours=1.0)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        dtm.update_trade("TEST-USDT", {"opened_at": old_opened_at})

        de.check_demo_positions(FakeClient(97.0))  # main.DOOM_STOP_ENABLED not patched - real default

        self.assertIsNotNone(dtm.get_active_trade("TEST-USDT"))

    def test_doom_stop_held_under_min_hold_does_nothing(self):
        import demo_engine as de
        import demo_trade_manager as dtm
        import main

        coin = _make_coin()
        coin["sl"] = 85.0
        de.open_demo_trade(coin, {}, FakeClient(100.0))  # just opened - well under DOOM_STOP_MIN_HOLD_SECONDS

        with patch.object(main, "DOOM_STOP_ENABLED", True):
            de.check_demo_positions(FakeClient(97.0))

        self.assertIsNotNone(dtm.get_active_trade("TEST-USDT"))

    def test_doom_stop_right_side_of_ema_does_not_fire(self):
        import demo_engine as de
        import demo_trade_manager as dtm
        import main

        coin = _make_coin()
        coin["sl"] = 85.0
        de.open_demo_trade(coin, {}, FakeClient(100.0))
        old_opened_at = (datetime.now(UTC) - timedelta(hours=1.0)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        dtm.update_trade("TEST-USDT", {"opened_at": old_opened_at})

        snapshot = {
            "price": 97.0, "atr_raw": 1.0, "rsi": 45.0, "macd_hist": -0.1, "ema20": 96.0,  # price still above ema20
            "volume_ratio": 1.0, "market_regime": "TREND_UP",
        }
        with patch.object(main, "DOOM_STOP_ENABLED", True), \
             patch("scanner.gather_coin_analysis", return_value=(object(), snapshot)):
            de.check_demo_positions(FakeClient(97.0))

        self.assertIsNotNone(dtm.get_active_trade("TEST-USDT"))

    def test_doom_stop_past_threshold_and_wrong_ema_side_closes(self):
        import demo_engine as de
        import demo_trade_manager as dtm
        import main

        coin = _make_coin()
        coin["sl"] = 85.0
        de.open_demo_trade(coin, {}, FakeClient(100.0))
        old_opened_at = (datetime.now(UTC) - timedelta(hours=1.0)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        dtm.update_trade("TEST-USDT", {"opened_at": old_opened_at})

        snapshot = {
            "price": 97.0, "atr_raw": 1.0, "rsi": 38.0, "macd_hist": -0.3, "ema20": 98.0,  # price below ema20
            "volume_ratio": 0.8, "market_regime": "TREND_DOWN",
        }
        with patch.object(main, "DOOM_STOP_ENABLED", True), \
             patch("scanner.gather_coin_analysis", return_value=(object(), snapshot)):
            de.check_demo_positions(FakeClient(97.0))  # 3% adverse, past DOOM_STOP_LOSS_PCT=2.5

        self.assertIsNone(dtm.get_active_trade("TEST-USDT"))
        close_events = [e for e in dtm.load_trade_log() if e.get("event") == "close"]
        self.assertEqual(len(close_events), 1)
        self.assertEqual(close_events[0]["reason"], "doom_stop")

    def test_doom_stop_ignores_positions_already_past_tp1(self):
        """Once be_moved=True, the SL is at breakeven (or ratcheted higher) - ANY
        price adverse enough to matter is, by construction, at/through that
        breakeven stop already, so the EXISTING runner-stop mechanism closes it
        first. This proves doom-stop's own `if not in_runner_phase` guard makes
        it unreachable here - the close reason must never be "doom_stop"."""
        import demo_engine as de
        import demo_trade_manager as dtm
        import main

        de.open_demo_trade(_make_coin(), {}, FakeClient(100.0))
        trade = dtm.get_active_trade("TEST-USDT")
        tp1_price = trade["meta"]["tp_plan"]["tp1"]["price"]
        de.check_demo_positions(FakeClient(tp1_price + 0.5))  # TP1 fill -> be_moved=True
        self.assertTrue(dtm.get_active_trade("TEST-USDT")["meta"]["be_moved"])

        old_opened_at = (datetime.now(UTC) - timedelta(hours=1.0)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        dtm.update_trade("TEST-USDT", {"opened_at": old_opened_at})

        with patch.object(main, "DOOM_STOP_ENABLED", True):
            de.check_demo_positions(FakeClient(tp1_price - 5.0))  # deep adverse relative to entry

        self.assertIsNone(dtm.get_active_trade("TEST-USDT"))
        close_events = [e for e in dtm.load_trade_log() if e.get("event") == "close"]
        self.assertEqual(len(close_events), 1)
        self.assertNotEqual(close_events[0]["reason"], "doom_stop")

    def test_no_open_positions_is_a_noop(self):
        import demo_engine as de

        de.check_demo_positions(FakeClient(100.0))  # should not raise with an empty journal


class DemoEngineIsolationTests(IsolatedCwdTestCase):
    def test_never_touches_real_trade_manager_or_coin_memory(self):
        import demo_engine as de

        with patch("trade_manager.open_trade") as mock_open, \
             patch("trade_manager.close_trade") as mock_close, \
             patch("coin_memory.register_trade_log_entry") as mock_register:
            de.open_demo_trade(_make_coin(), {}, FakeClient(100.0))
            de.check_demo_positions(FakeClient(90.0))

        mock_open.assert_not_called()
        mock_close.assert_not_called()
        mock_register.assert_not_called()

    def test_runner_management_never_touches_real_trade_manager(self):
        """Regression guard for a real bug caught during this feature's own
        development: _manage_demo_runner reused main._refresh_runner_indicator_snapshot,
        which defaults to the REAL trade_manager.update_trade - without explicitly
        passing demo_trade_manager.update_trade, it corrupted/crashed against the real
        active-trades store for a symbol that only exists in the demo journal."""
        import demo_engine as de
        import demo_trade_manager as dtm

        de.open_demo_trade(_make_coin(), {}, FakeClient(100.0))
        trade = dtm.get_active_trade("TEST-USDT")
        tp1_price = trade["meta"]["tp_plan"]["tp1"]["price"]
        de.check_demo_positions(FakeClient(tp1_price + 0.5))  # TP1 fill -> enters runner phase

        with patch("trade_manager.update_trade") as mock_update:
            de.check_demo_positions(FakeClient(tp1_price + 1.0))

        mock_update.assert_not_called()

    def test_real_pump_on_a_volatile_long_held_demo_runner_is_no_longer_discarded(self):
        """Demo-side mirror of the real TUT-USDT case (see
        test_integration_manage_runner_exits.py's real-side version): a genuine
        large pump on a volatile, long-held coin used to be discarded by the flat
        20% vs-entry cap - with an entry_snapshot.atr_percent and enough elapsed
        hold time, _manage_demo_runner must now accept it and ratchet the trailing
        stop instead of silently dropping every tick."""
        import demo_engine as de
        import demo_trade_manager as dtm

        coin = _make_coin()
        coin["atr"] = 3.0  # -> entry_snapshot.atr_percent = 3.0
        de.open_demo_trade(coin, {}, FakeClient(100.0))
        trade = dtm.get_active_trade("TEST-USDT")
        tp1_price = trade["meta"]["tp_plan"]["tp1"]["price"]
        de.check_demo_positions(FakeClient(tp1_price + 0.5))  # TP1 fill -> enters runner phase

        old_opened_at = (datetime.now(UTC) - timedelta(hours=15.0)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        dtm.update_trade("TEST-USDT", {"opened_at": old_opened_at})

        # ~22% above entry (100) - beyond the old flat 20% cap, within the new
        # ATR(3%)+15h-scaled tolerance (~29%).
        pumped_price = 122.0
        good_snapshot = {"price": pumped_price, "atr_raw": 2.0, "rsi": 65.0, "macd_hist": 0.3, "ema20": 115.0, "volume_ratio": 2.0}
        with patch("scanner.gather_coin_analysis", return_value=(object(), good_snapshot)):
            de.check_demo_positions(FakeClient(pumped_price))

        trade_after = dtm.get_active_trade("TEST-USDT")
        self.assertIsNotNone(trade_after)
        self.assertTrue(trade_after["meta"]["runner"]["trailing"]["active"])

    def test_implausible_ticker_price_triggers_demo_tagged_telegram_alert(self):
        """2026-08-20 demo-side counterpart to test_integration_manage_runner_exits.py's
        real-side wiring check - same alert helper, but demo trades must tag the
        message so the user can tell it's not a real position."""
        import demo_engine as de
        import demo_trade_manager as dtm

        de.open_demo_trade(_make_coin(), {}, FakeClient(100.0))
        trade = dtm.get_active_trade("TEST-USDT")
        tp1_price = trade["meta"]["tp_plan"]["tp1"]["price"]
        de.check_demo_positions(FakeClient(tp1_price + 0.5))  # TP1 fill -> enters runner phase

        # +100% from entry (100) - far past the tolerance floor regardless of ATR/hold-time.
        with patch("main.send_message", return_value=True) as mock_send:
            de.check_demo_positions(FakeClient(200.0))

        mock_send.assert_called_once()
        text = mock_send.call_args[0][0]
        self.assertIn("TEST-USDT", text)
        self.assertIn("демо", text)

        trade_after = dtm.get_active_trade("TEST-USDT")
        self.assertIsNotNone(trade_after["meta"].get("implausible_price_alert_at"))


class SetupDisagreementGateTests(IsolatedCwdTestCase):
    """2026-08-17: hard gate wired off the passive DISAGREE observer's own
    findings at scale (498 live observations - see config.py's
    SETUP_DISAGREEMENT_GATE_ENABLED comment). Patches demo_engine's own
    _setup_engine_disagrees rather than fabricating raw klines through
    scanner.calculate - setup_engine's own detection accuracy already has its
    dedicated test suite; this only needs to prove the gate is wired
    correctly into open_demo_trade."""

    def test_blocks_open_when_setup_engine_disagrees(self):
        """2026-09-07: DEMO_CONFLUENCE_GATES_ENABLED now also gates this check
        (see config.py) - patched True here since this test is specifically
        about SETUP_DISAGREEMENT_GATE_ENABLED's own wiring, independent of
        that separate observation-window flag (which currently defaults to
        False in config.py)."""
        import demo_engine as de
        import demo_trade_manager as dtm

        with patch("demo_engine.DEMO_CONFLUENCE_GATES_ENABLED", True):
            with patch.object(de, "_setup_engine_disagrees", return_value=True):
                result = de.open_demo_trade(_make_coin(), {}, FakeClient(100.0))

        self.assertFalse(result)
        self.assertIsNone(dtm.get_active_trade("TEST-USDT"))

    def test_allows_open_when_setup_engine_agrees_or_has_no_read(self):
        import demo_engine as de
        import demo_trade_manager as dtm

        with patch.object(de, "_setup_engine_disagrees", return_value=False):
            result = de.open_demo_trade(_make_coin(), {}, FakeClient(100.0))

        self.assertTrue(result)
        self.assertIsNotNone(dtm.get_active_trade("TEST-USDT"))

    def test_gate_disabled_via_config_never_blocks(self):
        import demo_engine as de
        import demo_trade_manager as dtm

        with patch("demo_engine.SETUP_DISAGREEMENT_GATE_ENABLED", False):
            with patch.object(de, "_setup_engine_disagrees", return_value=True) as mocked:
                result = de.open_demo_trade(_make_coin(), {}, FakeClient(100.0))
                mocked.assert_not_called()

        self.assertTrue(result)
        self.assertIsNotNone(dtm.get_active_trade("TEST-USDT"))

    def test_demo_confluence_gates_disabled_bypasses_disagreement_block(self):
        """2026-09-07: DEMO_CONFLUENCE_GATES_ENABLED=False (config.py's current
        default, for the observation window - see project_confluence_gate_audit_
        2026-09-07.md) must let the demo book open even when setup_engine
        actively disagrees - the offline replication found this "disagree"
        bucket does NOT underperform at scale, unlike the original n=24/n=80
        live samples this gate was built from."""
        import demo_engine as de
        import demo_trade_manager as dtm

        with patch("demo_engine.DEMO_CONFLUENCE_GATES_ENABLED", False):
            with patch.object(de, "_setup_engine_disagrees", return_value=True) as mocked:
                result = de.open_demo_trade(_make_coin(), {}, FakeClient(100.0))
                mocked.assert_not_called()

        self.assertTrue(result)
        self.assertIsNotNone(dtm.get_active_trade("TEST-USDT"))

    def test_gate_does_not_apply_to_breakout_shadow_manager(self):
        """The shadow book exists specifically to keep observing BREAKOUT
        unfiltered - the DISAGREE gate must never suppress it."""
        import demo_engine as de
        import breakout_shadow_manager as bsm

        with patch.object(de, "_setup_engine_disagrees", return_value=True) as mocked:
            result = de.open_demo_trade(_make_coin(), {}, FakeClient(100.0), manager=bsm)
            mocked.assert_not_called()

        self.assertTrue(result)
        self.assertIsNotNone(bsm.get_active_trade("TEST-USDT"))


class SetupEngineReadTests(IsolatedCwdTestCase):
    """2026-08-28: _setup_engine_read is the shared fetch-or-cache primitive
    behind both _setup_engine_confirms (exact-match, below) and
    main._coin_passes_confluence_gate (the actual gate as of the same-day
    correction - blocks only on active disagreement). No direction
    interpretation here, just the raw detect_setup result or None."""

    def test_fresh_fetch_returns_raw_setup_regardless_of_direction(self):
        import demo_engine as de

        fake_setup = {"direction": "SHORT", "setup_family": "FALSE_BREAKOUT", "structural_rr": 1.8}
        with patch("setup_disagreement_observer._fetch_df", return_value=object()), \
             patch.object(de.setup_engine, "detect_setup", return_value=fake_setup):
            result = de._setup_engine_read("TEST-USDT", FakeClient(100.0), 100.0, 2.0, 1.5)

        self.assertEqual(result, fake_setup)  # no LONG/SHORT filtering - raw passthrough

    def test_fresh_fetch_returns_none_when_no_setup_found(self):
        import demo_engine as de

        with patch("setup_disagreement_observer._fetch_df", return_value=object()), \
             patch.object(de.setup_engine, "detect_setup", return_value=None):
            result = de._setup_engine_read("TEST-USDT", FakeClient(100.0), 100.0, 2.0, 1.5)

        self.assertIsNone(result)

    def test_returns_none_on_df_fetch_failure(self):
        import demo_engine as de

        with patch("setup_disagreement_observer._fetch_df", return_value=None):
            result = de._setup_engine_read("TEST-USDT", FakeClient(100.0), 100.0, 2.0, 1.5)

        self.assertIsNone(result)

    def test_returns_none_on_detect_setup_exception(self):
        import demo_engine as de

        with patch("setup_disagreement_observer._fetch_df", return_value=object()), \
             patch.object(de.setup_engine, "detect_setup", side_effect=RuntimeError("boom")):
            result = de._setup_engine_read("TEST-USDT", FakeClient(100.0), 100.0, 2.0, 1.5)

        self.assertIsNone(result)

    def test_cached_setup_skips_fetch_entirely(self):
        import demo_engine as de

        fake_setup = {"direction": "LONG", "setup_family": "TREND_PULLBACK", "structural_rr": 1.6}
        with patch("setup_disagreement_observer._fetch_df") as mocked_fetch:
            result = de._setup_engine_read("TEST-USDT", FakeClient(100.0), 100.0, 2.0, 1.5, cached_setup=fake_setup)
            mocked_fetch.assert_not_called()

        self.assertEqual(result, fake_setup)


class SetupEngineConfirmsTests(IsolatedCwdTestCase):
    """2026-08-28: _setup_engine_confirms is the exact-match confluence check
    - kept as a directly-tested primitive (used for setup_family tagging's
    "did it actually match" question) but, as of the same-day correction, no
    longer used as the entry-dispatch gate itself (main._coin_passes_
    confluence_gate now blocks only on active disagreement - see its
    docstring). Fails CLOSED (None) on any uncertainty."""

    def test_fresh_fetch_returns_setup_dict_on_agreement(self):
        import demo_engine as de

        fake_setup = {"direction": "LONG", "setup_family": "BREAKOUT_RETEST", "structural_rr": 2.1}
        with patch("setup_disagreement_observer._fetch_df", return_value=object()), \
             patch.object(de.setup_engine, "detect_setup", return_value=fake_setup):
            result = de._setup_engine_confirms("TEST-USDT", FakeClient(100.0), "LONG", 100.0, 2.0, 1.5)

        self.assertEqual(result, fake_setup)

    def test_fresh_fetch_returns_none_on_disagreement(self):
        import demo_engine as de

        fake_setup = {"direction": "SHORT", "setup_family": "FALSE_BREAKOUT", "structural_rr": 1.8}
        with patch("setup_disagreement_observer._fetch_df", return_value=object()), \
             patch.object(de.setup_engine, "detect_setup", return_value=fake_setup):
            result = de._setup_engine_confirms("TEST-USDT", FakeClient(100.0), "LONG", 100.0, 2.0, 1.5)

        self.assertIsNone(result)

    def test_fresh_fetch_returns_none_when_no_setup_found(self):
        import demo_engine as de

        with patch("setup_disagreement_observer._fetch_df", return_value=object()), \
             patch.object(de.setup_engine, "detect_setup", return_value=None):
            result = de._setup_engine_confirms("TEST-USDT", FakeClient(100.0), "LONG", 100.0, 2.0, 1.5)

        self.assertIsNone(result)

    def test_returns_none_on_df_fetch_failure(self):
        import demo_engine as de

        with patch("setup_disagreement_observer._fetch_df", return_value=None):
            result = de._setup_engine_confirms("TEST-USDT", FakeClient(100.0), "LONG", 100.0, 2.0, 1.5)

        self.assertIsNone(result)

    def test_returns_none_on_detect_setup_exception(self):
        import demo_engine as de

        with patch("setup_disagreement_observer._fetch_df", return_value=object()), \
             patch.object(de.setup_engine, "detect_setup", side_effect=RuntimeError("boom")):
            result = de._setup_engine_confirms("TEST-USDT", FakeClient(100.0), "LONG", 100.0, 2.0, 1.5)

        self.assertIsNone(result)

    def test_cached_setup_skips_fetch_entirely(self):
        """The confluence gate reuses setup_disagreement_observer's per-cycle
        cache - a cache hit must never touch _fetch_df/get_klines again."""
        import demo_engine as de

        fake_setup = {"direction": "LONG", "setup_family": "TREND_PULLBACK", "structural_rr": 1.6}
        with patch("setup_disagreement_observer._fetch_df") as mocked_fetch:
            result = de._setup_engine_confirms(
                "TEST-USDT", FakeClient(100.0), "LONG", 100.0, 2.0, 1.5, cached_setup=fake_setup,
            )
            mocked_fetch.assert_not_called()

        self.assertEqual(result, fake_setup)

    def test_cached_none_means_no_setup_without_fetching(self):
        import demo_engine as de

        with patch("setup_disagreement_observer._fetch_df") as mocked_fetch:
            result = de._setup_engine_confirms(
                "TEST-USDT", FakeClient(100.0), "LONG", 100.0, 2.0, 1.5, cached_setup=None,
            )
        # cached_setup=None is indistinguishable from "no cache passed" by design
        # (see the function's own docstring) - falls back to a fresh fetch.
        mocked_fetch.assert_called_once()


if __name__ == "__main__":
    import unittest
    unittest.main()
