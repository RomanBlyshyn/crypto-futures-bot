from unittest.mock import patch

from tests.testutil import IsolatedCwdTestCase

AUTHORIZED_CHAT_ID = 555


def _callback_update(update_id, chat_id, data, callback_id="cb1"):
    return {
        "update_id": update_id,
        "callback_query": {"id": callback_id, "data": data, "message": {"chat": {"id": chat_id}}},
    }


class ResumeRealTradingCallbackRemovedTests(IsolatedCwdTestCase):
    """2026-08-23: the drawdown-pause mechanism (and its "resume_real_trading"
    Telegram callback) was removed per explicit user request - they judged
    the fixed-starting-deposit 10% threshold not correct and asked for the
    mechanism gone entirely. Regression guard: the callback is no longer
    handled specially (falls through to the generic unknown-action path,
    doesn't crash, doesn't call real_trading_state)."""

    def test_resume_callback_no_longer_does_anything_special(self):
        import main

        update = _callback_update(1, AUTHORIZED_CHAT_ID, "resume_real_trading")
        with patch.object(main, "CHAT_ID", str(AUTHORIZED_CHAT_ID)), \
             patch.object(main, "get_updates", return_value=[update]), \
             patch.object(main, "send_message") as mock_send:
            main.process_callback_updates(executor=None, account_info={}, symbol_limits={}, update_offset=None)

        mock_send.assert_not_called()

    def test_real_trading_state_has_no_automatic_drawdown_trigger(self):
        """2026-08-27 update: is_paused/set_paused legitimately exist again
        now (a fully manual toggle, see PauseResumeCallbackTests below) - what
        must never come back is an AUTOMATIC drawdown-based trigger."""
        import real_trading_state as rts

        self.assertFalse(hasattr(rts, "resume"))
        self.assertFalse(hasattr(rts, "check_drawdown"))


class RealTradingPausedGateTests(IsolatedCwdTestCase):
    """_real_trading_paused() now checks live AI-provider unavailability only.
    Demo trading never calls this - see project_known_issues.md's "demo never
    depends on AI". 2026-08-23: this used to also OR in a persisted drawdown
    pause - removed per explicit user request, see real_trading_state.py's
    module docstring."""

    def test_not_paused_when_nothing_is_wrong(self):
        import main

        with patch.object(main, "_ai_provider_ready", return_value=True):
            self.assertFalse(main._real_trading_paused())

    def test_paused_when_ai_provider_unavailable(self):
        import main

        with patch.object(main, "_ai_provider_ready", return_value=False):
            self.assertTrue(main._real_trading_paused())

    def test_ai_halt_clears_itself_once_provider_recovers_no_manual_action_needed(self):
        import main

        with patch.object(main, "_ai_provider_ready", return_value=False):
            self.assertTrue(main._real_trading_paused())
        with patch.object(main, "_ai_provider_ready", return_value=True):
            self.assertFalse(main._real_trading_paused())


class SafetyGuardStatusTests(IsolatedCwdTestCase):
    """2026-08-27: MAX_CONSECUTIVE_BOT_LOSSES (auto-block after N losses in a
    row) removed per explicit user request, replaced with the fully manual
    pause tested in PauseResumeCallbackTests. DAILY_MAX_BOT_LOSS_USDT is
    untouched - still the only automatic trigger left here."""

    @staticmethod
    def _today_iso():
        from datetime import UTC, datetime

        return datetime.now(UTC).date().isoformat()

    def _bot_close(self, symbol, profit, ts=None):
        return {
            "event": "close", "symbol": symbol, "source": "BOT_RECOMMENDED",
            "profit": profit, "timestamp": ts or f"{self._today_iso()}T10:00:00Z",
        }

    def test_not_blocked_with_no_history(self):
        import main

        status = main._safety_guard_status()
        self.assertFalse(status["blocked"])

    def test_blocked_once_daily_loss_cap_exceeded(self):
        import main
        import trade_manager

        for entry in [self._bot_close("A-USDT", -8.0), self._bot_close("B-USDT", -8.0)]:
            trade_manager.append_trade_log(entry)

        status = main._safety_guard_status()
        self.assertTrue(status["blocked"])
        self.assertIn("daily bot PnL", status["reason"])

    def test_a_long_losing_streak_alone_no_longer_blocks_anything(self):
        """The exact regression this replaces: 5 losses in a row, each too
        small to trip the daily $ cap, must NOT block - there is no streak-
        count trigger left in this function."""
        import main
        import trade_manager

        for i in range(5):
            trade_manager.append_trade_log(self._bot_close(f"SYM{i}-USDT", -0.5))

        status = main._safety_guard_status()
        self.assertFalse(status["blocked"])
        self.assertNotIn("consecutive_losses", status)

    def test_non_bot_and_stale_events_are_excluded_from_daily_pnl(self):
        import main
        import trade_manager

        trade_manager.append_trade_log(self._bot_close("EXT-USDT", -100.0))
        trade_manager.append_trade_log({**self._bot_close("EXT2-USDT", -100.0), "source": "EXTERNAL"})
        trade_manager.append_trade_log(self._bot_close("OLD-USDT", -100.0, ts="2026-01-01T10:00:00Z"))

        status = main._safety_guard_status()
        self.assertAlmostEqual(status["daily_bot_realized_pnl"], -100.0, places=2)


class DispatchAutonomousRealOpenTests(IsolatedCwdTestCase):
    def _coin(self):
        return {"symbol": "AUTO-USDT", "signal": "LONG", "entry": 100.0, "sl": 97.0, "final_score": 90.0}

    def test_discards_the_candidate_entirely_while_paused(self):
        """Per the user's explicit ask: nothing opens, nothing gets logged,
        nothing gets sent anywhere while paused - not queued for later."""
        import main

        with patch.object(main, "_real_trading_paused", return_value=True), \
             patch.object(main, "execute_open_action") as mock_open, \
             patch.object(main, "send_message") as mock_send:
            main._dispatch_autonomous_real_open(None, self._coin(), {}, {})

        mock_open.assert_not_called()
        mock_send.assert_not_called()

    def test_successful_open_sends_informational_message_with_no_buttons(self):
        import main
        import trade_manager

        trade_manager.open_trade(
            symbol="AUTO-USDT", side="LONG", entry_price=100.0, quantity=1.0,
            stop_loss=97.0, take_profits={"tp1": 104.5, "tp2": 106.0}, leverage=10,
            risk_data={"margin_used": 10.0},
        )

        with patch.object(main, "_real_trading_paused", return_value=False), \
             patch.object(main, "execute_open_action", return_value=True), \
             patch.object(main, "send_message", return_value=True) as mock_send, \
             patch.object(main, "add_trade") as mock_add_trade:
            main._dispatch_autonomous_real_open(None, self._coin(), {}, {})

        mock_send.assert_called_once()
        text = mock_send.call_args[0][0]
        self.assertIn("AUTO-USDT", text)
        call_kwargs = mock_send.call_args[1] if len(mock_send.call_args) > 1 else {}
        self.assertNotIn("reply_markup", call_kwargs)
        mock_add_trade.assert_called_once()

    def test_failed_open_stays_silent(self):
        import main

        with patch.object(main, "_real_trading_paused", return_value=False), \
             patch.object(main, "execute_open_action", return_value=False), \
             patch.object(main, "send_message") as mock_send, \
             patch.object(main, "add_trade") as mock_add_trade:
            main._dispatch_autonomous_real_open(None, self._coin(), {}, {})

        mock_send.assert_not_called()
        mock_add_trade.assert_not_called()


class CaptureRealStartingDepositTests(IsolatedCwdTestCase):
    """2026-08-23: replaces the old drawdown-pause circuit breaker (removed
    per explicit user request) - all that remains is lazily capturing the
    first live balance for /stats real's ROI% reference, with no pause/alert
    behavior attached to it anymore."""

    def test_noop_when_autonomous_trading_disabled(self):
        import main
        import real_trading_state as rts

        with patch.object(main, "REAL_AUTONOMOUS_TRADING_ENABLED", False):
            main._capture_real_starting_deposit({"account_balance": 50.0})

        self.assertIsNone(rts.load_state()["starting_deposit"])

    def test_captures_starting_deposit_once(self):
        import main
        import real_trading_state as rts

        with patch.object(main, "REAL_AUTONOMOUS_TRADING_ENABLED", True):
            main._capture_real_starting_deposit({"account_balance": 100.0})
            main._capture_real_starting_deposit({"account_balance": 50.0})  # large later loss

        self.assertEqual(rts.load_state()["starting_deposit"], 100.0)

    def test_never_sends_a_telegram_message_regardless_of_balance(self):
        import main

        with patch.object(main, "REAL_AUTONOMOUS_TRADING_ENABLED", True), \
             patch.object(main, "send_message") as mock_send:
            main._capture_real_starting_deposit({"account_balance": 100.0})
            main._capture_real_starting_deposit({"account_balance": 10.0})  # 90% "drawdown"

        mock_send.assert_not_called()


class ManualFlowUntouchedRegressionTests(IsolatedCwdTestCase):
    """REAL_AUTONOMOUS_TRADING_ENABLED=False must instantly restore today's
    fully-manual flow with no other code changes needed - source-inspection
    guard, same idiom as OnScanProgressExclusionTests in
    tests/test_unit_runner_management.py."""

    def test_both_the_autonomous_and_manual_paths_still_exist_in_source(self):
        """2026-08-21 restructure: autonomous dispatch now fires inline in the
        core-score tier1/tier2 pass (via _maybe_dispatch_real), not from the
        old tier1_pool/AI-consult loop - tier1_pool is only ever populated
        when the flag is off, so the manual "Відкрити" flow below it is
        naturally inert (never iterated) under autonomous mode, not deleted."""
        import inspect
        import main

        source = inspect.getsource(main.main)
        self.assertIn("def _maybe_dispatch_real(coin", source)
        self.assertIn("_dispatch_autonomous_real_open(executor, coin, account_info, symbol_limits)", source)
        self.assertIn("if not REAL_AUTONOMOUS_TRADING_ENABLED:\n                    tier1_pool.append(coin)", source)
        self.assertIn("make_inline_buttons(coin)", source)
        self.assertIn("reply_markup=make_inline_buttons(coin)", source)

    def test_real_dispatch_fires_for_tier2_signals_too_not_just_tier1(self):
        """2026-08-21 fix: the user's own correction after 7 real-trade-free
        hours - demo's validated profitability comes from tier1 (score>=85)
        AND tier2 (score>=65) signals combined, so real trading must dispatch
        on the same bar demo does, not just the historically tier1-only
        Telegram-approval threshold."""
        import inspect
        import main

        source = inspect.getsource(main.main)
        tier2_branch_start = source.index("elif score >= tier2_threshold:")
        tier3_branch_start = source.index("elif score >= tier3_threshold:")
        tier2_branch = source[tier2_branch_start:tier3_branch_start]

        # 2026-08-23: demo_engine.open_demo_trade now called indirectly via the
        # _maybe_open_demo helper (adds the weekend-window gate) - same demo-
        # open behavior on this tier, just no longer inlined at the call site.
        self.assertIn("_maybe_open_demo(coin)", tier2_branch)
        self.assertIn("_maybe_dispatch_real(coin)", tier2_branch)

    def test_real_dispatch_skips_breakout_regime_same_gate_as_demo(self):
        """2026-08-22 fix: found live - BREAKOUT regime is a confirmed net
        loser (config.py's BREAKOUT_DEMO_GATE_ENABLED comment: ~25-28% win
        rate across two independent samples) and demo already diverts it away
        from the real demo book via _demo_manager_for_coin, but the new
        autonomous real dispatch had no equivalent gate - overnight, 37/50
        real opens (74%) were BREAKOUT, 9W/24L on the ones that closed,
        driving the negative real P&L. _maybe_dispatch_real must skip BREAKOUT
        coins before ever reaching execute_open_action."""
        import inspect
        import main

        source = inspect.getsource(main.main)
        fn_start = source.index("def _maybe_dispatch_real(coin")
        fn_end = source.index("\n        for coin in scored_coins:", fn_start)
        fn_body = source[fn_start:fn_end]

        self.assertIn("BREAKOUT_DEMO_GATE_ENABLED", fn_body)
        self.assertIn('coin.get("market_regime")', fn_body)
        self.assertIn('"BREAKOUT"', fn_body)

    def test_real_dispatch_skips_setup_disagree_same_gate_as_demo(self):
        """2026-08-22 fix, same class of gap as the BREAKOUT one above - the
        user's explicit ask was for real to match demo exactly. config.py's
        SETUP_DISAGREEMENT_GATE_ENABLED (498 live observations: old core wrong
        54-60% of the time on disagreement) was deliberately demo-only from
        back when real trading was manual/Telegram-approved - stale reasoning
        now that real trading is autonomous. _maybe_dispatch_real must run the
        same demo_engine._setup_engine_disagrees check before dispatching."""
        import inspect
        import main

        source = inspect.getsource(main.main)
        fn_start = source.index("def _maybe_dispatch_real(coin")
        fn_end = source.index("\n        for coin in scored_coins:", fn_start)
        fn_body = source[fn_start:fn_end]

        self.assertIn("SETUP_DISAGREEMENT_GATE_ENABLED", fn_body)
        self.assertIn("demo_engine._setup_engine_disagrees", fn_body)


class WeekendTradingGateTests(IsolatedCwdTestCase):
    """2026-08-23: the user's own read of real_trading_state.json + demo_trade_
    stats.json - real losses since Saturday matched a weekend-specific
    performance drop confirmed in demo's own parameter-identical history over
    the same week (Wed/Thu/Fri win rate 54-69% profitable, Sat/Sun 17-28% net-
    negative). New-open dispatch for both books now checks trading_calendar.
    is_weekend_trading_closed() before ever reaching execute_open_action/
    open_demo_trade - existing position management is untouched.

    2026-08-29: gated behind WEEKEND_TRADING_GATE_ENABLED, turned OFF by the
    user's explicit request - that evidence was gathered entirely under the
    OLD final_score entry gate, superseded 2026-08-28 by CONFLUENCE_GATE_
    ENABLED, which selects a very different population. Worth re-testing
    under the new gate before trusting the old weekend numbers again."""

    def test_real_dispatch_checks_weekend_window_gated_by_flag(self):
        import inspect
        import main

        source = inspect.getsource(main.main)
        fn_start = source.index("def _maybe_dispatch_real(coin")
        fn_end = source.index("def _maybe_open_demo(coin", fn_start)
        fn_body = source[fn_start:fn_end]

        self.assertIn("WEEKEND_TRADING_GATE_ENABLED and trading_calendar.is_weekend_trading_closed()", fn_body)

    def test_demo_dispatch_checks_weekend_window_but_exempts_shadow_books(self):
        """Only the pure demo book (manager_for_coin is None) pauses - a
        BREAKOUT-regime coin routed to breakout_shadow_manager must keep
        opening regardless, same principle as Momentum's always-on shadow
        pipeline (see _demo_manager_for_coin's own docstring)."""
        import inspect
        import main

        source = inspect.getsource(main.main)
        fn_start = source.index("def _maybe_open_demo(coin")
        fn_end = source.index("\n        for coin in scored_coins:", fn_start)
        fn_body = source[fn_start:fn_end]

        self.assertIn("WEEKEND_TRADING_GATE_ENABLED and trading_calendar.is_weekend_trading_closed()", fn_body)
        self.assertIn("manager_for_coin is None", fn_body)

    def test_gate_disabled_by_default(self):
        import config

        self.assertFalse(config.WEEKEND_TRADING_GATE_ENABLED)

    def test_idle_wait_learning_batch_uses_weekend_overrides(self):
        """2026-08-23: Learning Engine gets bigger/more frequent passes during
        the weekend window instead of sitting idle (user's explicit ask -
        redirect the capacity new-open evaluation would've used)."""
        import inspect
        import main

        source = inspect.getsource(main.wait_with_callback_polling)

        self.assertIn("trading_calendar.is_weekend_trading_closed()", source)
        self.assertIn("LEARNING_BATCH_SIZE_WEEKEND", source)
        self.assertIn("LEARNING_BATCH_TIME_BUDGET_SECONDS_WEEKEND", source)
        self.assertIn("LEARNING_BATCH_MIN_INTERVAL_SECONDS_WEEKEND", source)


class BtcTrendGateTests(IsolatedCwdTestCase):
    """2026-08-27: 632 real+demo closed trades cross-tabbed by (side, BTC's
    own EMA-trend state at entry) found SHORT fired while BTC's own stack was
    bullish was the worst segment in the whole dataset (n=80, win rate 18.8%,
    -$153.68) - see btc_trend_gate.py's module docstring for the full
    evidence. Same wiring pattern as the BREAKOUT/weekend gates: real skips
    the candidate outright, demo skips only for the pure book (breakout_
    shadow_manager stays exempt, same principle as the weekend gate).

    2026-09-03: both call sites now use short_blocked_unless_btc_bear instead
    of short_blocked_by_btc_bull - extends the block to SHORT-during-SIDE too,
    see that function's docstring."""

    def test_real_dispatch_checks_btc_trend_gate(self):
        import inspect
        import main

        source = inspect.getsource(main.main)
        fn_start = source.index("def _maybe_dispatch_real(coin")
        fn_end = source.index("\n        for coin in scored_coins:", fn_start)
        fn_body = source[fn_start:fn_end]

        self.assertIn("BTC_TREND_GATE_ENABLED", fn_body)
        self.assertIn("btc_trend_gate.short_blocked_unless_btc_bear", fn_body)

    def test_demo_dispatch_checks_btc_trend_gate_but_exempts_shadow_books(self):
        import inspect
        import main

        source = inspect.getsource(main.main)
        fn_start = source.index("def _maybe_open_demo(coin")
        fn_end = source.index("\n        for coin in scored_coins:", fn_start)
        fn_body = source[fn_start:fn_end]

        self.assertIn("BTC_TREND_GATE_ENABLED", fn_body)
        self.assertIn("btc_trend_gate.short_blocked_unless_btc_bear", fn_body)
        self.assertIn("manager_for_coin is None", fn_body)


class ConfluenceGateDispatchTests(IsolatedCwdTestCase):
    """2026-08-28: replaces the final_score/tier-threshold dispatch decision -
    see CONFLUENCE_GATE_ENABLED's config.py comment for the full evidence and
    history. Direct win/loss feature analysis found final_score has ~zero
    correlation with outcome. The gate's FIRST version (08-28) required an
    exact match - a PF-based retrospective on 748 trades then found that would
    have rejected 93%% of volume for barely any PF improvement, so it was
    corrected the same day to block only on active disagreement (89.3%% of
    volume retained).

    2026-08-31: REVERTED back to a hard match. The 08-28 PF retrospective
    measured whether reaching OUR OWN R-multiple targets was more common with a
    match - it never checked whether the underlying directional call itself
    beats random chance. Measured directly (does price simply end up on the
    signaled side at a fixed horizon, ignoring our own SL/TP/timeout entirely):
    the unfiltered population was BELOW a coinflip and got worse with time
    (44.8/37.4/40.0/32.6%% at 1h/4h/8h/24h across 310 real trades), while the
    24/310 hard-match subset was above coinflip at every horizon
    (70.8/62.5/62.5/54.2%%). Volume drops to ~7-8%% of what the disagreement-
    only gate allowed - deliberate given the directional evidence."""

    def test_dispatch_loop_wires_confluence_gate(self):
        import inspect
        import main

        source = inspect.getsource(main.main)
        fn_start = source.index('for coin in scored_coins:\n            score = float(coin.get("final_score")')
        fn_end = source.index("_capture_real_starting_deposit(account_info)", fn_start)
        fn_body = source[fn_start:fn_end]

        self.assertIn("CONFLUENCE_GATE_ENABLED", fn_body)
        self.assertIn("_coin_passes_confluence_gate(coin, setup_confluence_cache, client)", fn_body)
        self.assertIn("_maybe_open_demo(coin)", fn_body)
        self.assertIn("_maybe_dispatch_real(coin)", fn_body)

        # revert path: the exact pre-2026-08-28 tier1/tier2/tier3 branch must
        # still exist unchanged, reachable when CONFLUENCE_GATE_ENABLED=False.
        self.assertIn("if ai_picked or score >= tier1_threshold:", fn_body)
        self.assertIn("elif score >= tier2_threshold:", fn_body)
        self.assertIn("elif score >= tier3_threshold:", fn_body)
        self.assertIn("tier1_pool.append(coin)", fn_body)

    def test_setup_disagreement_cycle_result_feeds_the_confluence_cache(self):
        """The confluence gate reuses setup_disagreement_observer.observe_cycle's
        own per-cycle detect_setup calls instead of paying for a second klines
        fetch - see setup_disagreement_observer.observe's setup_cache param."""
        import inspect
        import main

        source = inspect.getsource(main.main)
        self.assertIn('_run_setup_disagreement_cycle(scored_coins + wait_coins, client)', source)
        self.assertIn('setup_confluence_cache', source)
        self.assertIn('.get("setups")', source)

    def test_coin_passes_confluence_gate_matching_setup_passes_and_tags_coin(self):
        """A real behavioral test (not source-inspection) against
        _coin_passes_confluence_gate directly, since it's a standalone
        module-level function precisely for this reason."""
        import main

        coin = {"symbol": "TEST-USDT", "signal": "LONG", "entry": 100.0, "atr": 2.0, "volume_ratio": 1.5}
        fake_setup = {"direction": "LONG", "setup_family": "BREAKOUT_RETEST", "structural_rr": 2.4}
        cache = {"TEST-USDT": fake_setup}

        result = main._coin_passes_confluence_gate(coin, cache, client=None)

        self.assertEqual(result, fake_setup)
        self.assertEqual(coin["setup_confirmation"], fake_setup)

    def test_coin_passes_confluence_gate_active_disagreement_blocks_and_tags_none(self):
        import main

        coin = {"symbol": "TEST-USDT", "signal": "LONG", "entry": 100.0, "atr": 2.0, "volume_ratio": 1.5}
        cache = {"TEST-USDT": {"direction": "SHORT", "setup_family": "FALSE_BREAKOUT", "structural_rr": 1.9}}

        result = main._coin_passes_confluence_gate(coin, cache, client=None)

        self.assertIsNone(result)
        self.assertIsNone(coin["setup_confirmation"])

    def test_coin_passes_confluence_gate_no_setup_found_blocks(self):
        """2026-08-31 reverted to a hard match (see _coin_passes_confluence_gate's
        docstring): directional hit-rate on the unfiltered population measured
        below a coinflip (44.8/37.4/40.0/32.6% at 1h/4h/8h/24h across 310 real
        trades) while the hard-match subset measured above coinflip at every
        horizon (70.8/62.5/62.5/54.2%). A genuine "Setup Engine found nothing"
        read now blocks, same as an active disagreement - no more "pass without
        a match" case."""
        import main

        coin = {"symbol": "TEST-USDT", "signal": "LONG", "entry": 100.0, "atr": 2.0, "volume_ratio": 1.5}
        cache = {"TEST-USDT": None}  # a definitive "no setup" cache hit

        result = main._coin_passes_confluence_gate(coin, cache, client=None)

        self.assertIsNone(result)
        self.assertIsNone(coin["setup_confirmation"])

    def test_coin_passes_confluence_gate_short_signal_maps_to_short_position_side(self):
        import main

        coin = {"symbol": "TEST-USDT", "signal": "SHORT", "entry": 100.0, "atr": 2.0, "volume_ratio": 1.5}
        fake_setup = {"direction": "SHORT", "setup_family": "LEVEL_REJECTION", "structural_rr": 1.7}
        cache = {"TEST-USDT": fake_setup}

        result = main._coin_passes_confluence_gate(coin, cache, client=None)

        self.assertEqual(result, fake_setup)

    def test_coin_passes_confluence_gate_short_signal_active_disagreement_blocks(self):
        """SHORT signal, Setup Engine independently reads LONG - active
        disagreement, must block (mirrors the LONG-signal case above)."""
        import main

        coin = {"symbol": "TEST-USDT", "signal": "SHORT", "entry": 100.0, "atr": 2.0, "volume_ratio": 1.5}
        cache = {"TEST-USDT": {"direction": "LONG", "setup_family": "TREND_PULLBACK", "structural_rr": 1.6}}

        result = main._coin_passes_confluence_gate(coin, cache, client=None)

        self.assertIsNone(result)

    def test_breakout_shadow_routing_stays_exempt_from_confluence_gate(self):
        """2026-08-28 fix: the confluence gate sits UPSTREAM of
        _demo_manager_for_coin's BREAKOUT->breakout_shadow_manager routing in the
        dispatch loop - a BREAKOUT coin that fails confluence must still reach
        the shadow book, same exemption principle already applied to the
        weekend/BTC-trend gates inside _maybe_open_demo itself. Source-inspection:
        _demo_manager_for_coin(coin) must be checked BEFORE
        _coin_passes_confluence_gate in the dispatch loop body."""
        import inspect
        import main

        source = inspect.getsource(main.main)
        fn_start = source.index('for coin in scored_coins:\n            score = float(coin.get("final_score")')
        fn_end = source.index("_capture_real_starting_deposit(account_info)", fn_start)
        fn_body = source[fn_start:fn_end]

        manager_check_pos = fn_body.index("_demo_manager_for_coin(coin) is not None")
        gate_call_pos = fn_body.index("_coin_passes_confluence_gate(coin, setup_confluence_cache, client)")
        self.assertLess(manager_check_pos, gate_call_pos)

    def test_demo_confluence_gates_override_reopens_demo_but_never_real(self):
        """2026-09-07: DEMO_CONFLUENCE_GATES_ENABLED=False lets the demo book
        re-observe candidates the confluence gate would otherwise discard
        (offline replication at n=2413-6218 found the n=24 evidence behind the
        gate doesn't hold at scale - see project_confluence_gate_audit_
        2026-09-07.md), but must NEVER let real trading bypass the gate - this
        asserts the bypass branch calls _maybe_open_demo but not
        _maybe_dispatch_real, via the same source-inspection pattern as the
        other dispatch-loop tests in this class (main() has too many live-
        client side effects to invoke directly in a unit test)."""
        import inspect
        import main

        source = inspect.getsource(main.main)
        fn_start = source.index('for coin in scored_coins:\n            score = float(coin.get("final_score")')
        fn_end = source.index("_capture_real_starting_deposit(account_info)", fn_start)
        fn_body = source[fn_start:fn_end]

        block_start = fn_body.index("if confirming is None:")
        # The bypass block ends at its own "continue" - the one immediately
        # after the "if not DEMO_CONFLUENCE_GATES_ENABLED:" sub-block, well
        # before the ENTRY_QUALITY_GATE_ENABLED check for the confirming-passed path.
        block_end = fn_body.index("ENTRY_QUALITY_GATE_ENABLED and _coin_fails_entry_quality(coin):", block_start)
        block = fn_body[block_start:block_end]

        self.assertIn("DEMO_CONFLUENCE_GATES_ENABLED", block)
        self.assertIn("gate_bypass_reason", block)
        self.assertIn("_maybe_open_demo(coin)", block)
        self.assertNotIn("_maybe_dispatch_real(coin)", block)


class EntryQualityGateTests(IsolatedCwdTestCase):
    """2026-09-02: see ENTRY_QUALITY_GATE_ENABLED in config.py for the full
    evidence trail. FIRST shipped same day as a blanket "block all LONG" gate
    (SHORT_ONLY_ENTRY_GATE_ENABLED) after a pooled 310-trade factor-lift found
    SHORT beats LONG on average (42.86% vs 32.42%) - the user immediately
    called this out as the same blunt binary-flip mistake as
    INVERT_DEMO_SIGNAL_ENABLED, just aimed the other direction. Corrected the
    same day: split the factor-lift analysis separately per side instead of
    pooling. LONG's own split found ONE clean, high-n, monotonic factor -
    atr_percent - where only the top third (highest-volatility LONG entries)
    is bad (21.92% win rate); low+mid (atr_percent<=2.46, n=147) win 37.41%,
    close to SHORT's own average. SHORT is never blocked by this gate - a
    trust_score>=45 lead looked promising (56.0%, n=25) but n=25 is thin,
    same size territory as the n=24 confluence sample that didn't hold up at
    n=228 two days earlier, so it's logged as an observed lead in config.py,
    not gated on yet."""

    def test_coin_signal_is_long_true_for_long_and_buy(self):
        import main

        self.assertTrue(main._coin_signal_is_long({"signal": "LONG"}))
        self.assertTrue(main._coin_signal_is_long({"signal": "buy"}))

    def test_coin_signal_is_long_false_for_short_and_missing(self):
        import main

        self.assertFalse(main._coin_signal_is_long({"signal": "SHORT"}))
        self.assertFalse(main._coin_signal_is_long({"signal": "sell"}))
        self.assertFalse(main._coin_signal_is_long({}))

    def test_high_atr_long_fails_entry_quality(self):
        import main

        self.assertTrue(main._coin_fails_entry_quality({"signal": "LONG", "atr": 3.0}))

    def test_calm_long_passes_entry_quality(self):
        import main

        self.assertFalse(main._coin_fails_entry_quality({"signal": "LONG", "atr": 1.2}))

    def test_long_at_exact_threshold_passes(self):
        """Boundary is exclusive (> not >=) - a LONG exactly at the threshold
        must not be blocked."""
        import main
        from config import ENTRY_QUALITY_LONG_MAX_ATR_PERCENT

        self.assertFalse(main._coin_fails_entry_quality({"signal": "LONG", "atr": ENTRY_QUALITY_LONG_MAX_ATR_PERCENT}))

    def test_short_never_fails_entry_quality_regardless_of_atr(self):
        """SHORT is never blocked by this gate today, at any volatility -
        confirmed no accidental symmetry bug applying the LONG threshold to
        SHORT too."""
        import main

        self.assertFalse(main._coin_fails_entry_quality({"signal": "SHORT", "atr": 10.0}))

    def test_missing_or_zero_atr_does_not_block(self):
        """Fail-open on missing/unreadable data, matching every other gate's
        convention in this file - a data gap must not silently veto a trade."""
        import main

        self.assertFalse(main._coin_fails_entry_quality({"signal": "LONG"}))
        self.assertFalse(main._coin_fails_entry_quality({"signal": "LONG", "atr": 0}))

    def test_dispatch_loop_wires_entry_quality_gate_after_confluence_gate(self):
        """Source-inspection: the gate must be checked AFTER the confluence
        gate passes (only trims an already-qualified population) and BEFORE
        _maybe_open_demo/_maybe_dispatch_real, so a blocked coin never reaches
        either dispatch path."""
        import inspect
        import main

        source = inspect.getsource(main.main)
        fn_start = source.index('for coin in scored_coins:\n            score = float(coin.get("final_score")')
        fn_end = source.index("_capture_real_starting_deposit(account_info)", fn_start)
        fn_body = source[fn_start:fn_end]

        self.assertIn("ENTRY_QUALITY_GATE_ENABLED", fn_body)
        self.assertIn("_coin_fails_entry_quality(coin)", fn_body)

        confluence_call_pos = fn_body.index("_coin_passes_confluence_gate(coin, setup_confluence_cache, client)")
        gate_pos = fn_body.index("ENTRY_QUALITY_GATE_ENABLED")
        open_demo_pos = fn_body.index("_maybe_open_demo(coin)", gate_pos)
        self.assertLess(confluence_call_pos, gate_pos)
        self.assertLess(gate_pos, open_demo_pos)

    def test_breakout_shadow_routing_stays_exempt_from_entry_quality_gate(self):
        """Same exemption as the confluence gate: _demo_manager_for_coin's
        BREAKOUT routing check (and its `continue`) must sit before the entry
        quality gate, so a high-ATR LONG BREAKOUT coin still reaches the
        shadow book uninterrupted."""
        import inspect
        import main

        source = inspect.getsource(main.main)
        fn_start = source.index('for coin in scored_coins:\n            score = float(coin.get("final_score")')
        fn_end = source.index("_capture_real_starting_deposit(account_info)", fn_start)
        fn_body = source[fn_start:fn_end]

        manager_check_pos = fn_body.index("_demo_manager_for_coin(coin) is not None")
        gate_pos = fn_body.index("ENTRY_QUALITY_GATE_ENABLED")
        self.assertLess(manager_check_pos, gate_pos)


class CheckWeekendTradingTransitionTests(IsolatedCwdTestCase):
    """2026-08-29: WEEKEND_TRADING_GATE_ENABLED defaults to False (user's
    explicit request, see config.py's comment) - the transition announcement
    must never send while it's off, since "нові позиції не відкриваються"
    would be a lie when the gate itself isn't pausing anything. Tests that
    need to see the message explicitly patch the flag True."""

    def test_sends_closed_message_on_open_to_closed_transition(self):
        import main

        with patch.object(main, "WEEKEND_TRADING_GATE_ENABLED", True), \
             patch.object(main.trading_calendar, "check_transition", return_value="closed"), \
             patch.object(main, "send_message") as mock_send:
            main._check_weekend_trading_transition()

        mock_send.assert_called_once()
        self.assertIn("ЗАКРИТА", mock_send.call_args.args[0])

    def test_sends_open_message_on_closed_to_open_transition(self):
        import main

        with patch.object(main, "WEEKEND_TRADING_GATE_ENABLED", True), \
             patch.object(main.trading_calendar, "check_transition", return_value="open"), \
             patch.object(main, "send_message") as mock_send:
            main._check_weekend_trading_transition()

        mock_send.assert_called_once()
        self.assertIn("ВІДКРИТА", mock_send.call_args.args[0])

    def test_no_message_when_no_transition(self):
        import main

        with patch.object(main, "WEEKEND_TRADING_GATE_ENABLED", True), \
             patch.object(main.trading_calendar, "check_transition", return_value=None), \
             patch.object(main, "send_message") as mock_send:
            main._check_weekend_trading_transition()

        mock_send.assert_not_called()

    def test_check_transition_failure_does_not_raise(self):
        import main

        with patch.object(main, "WEEKEND_TRADING_GATE_ENABLED", True), \
             patch.object(main.trading_calendar, "check_transition", side_effect=RuntimeError("boom")), \
             patch.object(main, "send_message") as mock_send:
            main._check_weekend_trading_transition()  # must not raise

        mock_send.assert_not_called()

    def test_gate_disabled_by_default_never_sends_even_on_a_real_transition(self):
        import main

        with patch.object(main.trading_calendar, "check_transition", return_value="closed"), \
             patch.object(main, "send_message") as mock_send:
            main._check_weekend_trading_transition()  # WEEKEND_TRADING_GATE_ENABLED not patched - real default (False)

        mock_send.assert_not_called()

    def test_gate_disabled_still_calls_check_transition_to_keep_state_current(self):
        """State tracking (trading_calendar_state.json) must stay current
        even while the gate is off, so re-enabling later picks up cleanly."""
        import main

        with patch.object(main.trading_calendar, "check_transition", return_value="closed") as mocked:
            main._check_weekend_trading_transition()

        mocked.assert_called_once()


if __name__ == "__main__":
    import unittest
    unittest.main()
