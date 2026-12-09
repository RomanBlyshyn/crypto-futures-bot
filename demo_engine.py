"""Local paper-trading simulation of every signal sent to Telegram, for
self-analysis of "what if I opened everything I sent."

BingX doesn't offer a separate demo-trading API/account, so there is no second
exchange account or client here - positions are purely virtual, tracked locally
in demo_trade_manager.py's own journal, and "filled" by comparing the real
market's current ticker price (read via the bot's existing, already-authenticated
`client` - a plain read-only call, no separate credentials needed) against the
stored SL/TP levels each cycle. No order is ever placed anywhere.

Fully isolated from the real account: never imports trade_manager or coin_memory -
these results must never touch the real journal or the trust scores used for live
trading decisions.

Reuses main.py's pure SL/TP price-math helpers via a *deferred* `import main`
inside each function body rather than a top-level import - main.py imports this
module at its own top level (like learning_engine), so importing main back at
module load time here would be circular. Deferring the import until a function
actually runs is safe because by then main.py has already finished loading.
"""

import time
from datetime import UTC, datetime
from typing import Any, Dict

import breakout_shadow_manager
import demo_trade_manager
import risk_sizing
import setup_engine
from config import (
    DEMO_TRADING_ENABLED,
    DEMO_MARGIN_PERCENT,
    DEMO_LEVERAGE,
    DEMO_STARTING_BALANCE_USD,
    DEMO_MAX_OPEN_POSITIONS,
    DEMO_CONFLUENCE_GATES_ENABLED,
    FINAL_SCORE_TIER1,
    FINAL_SCORE_TIER2,
    FINAL_SCORE_TIER3,
    SETUP_DISAGREEMENT_GATE_ENABLED,
    TP_SPLIT_PCTS,
)


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


def _setup_engine_disagrees(symbol: str, client, position_side: str, entry_price: float, atr_percent: Any, volume_ratio: Any) -> bool:
    """2026-08-17 DISAGREE hard gate - see config.py's SETUP_DISAGREEMENT_GATE_
    ENABLED comment for the evidence this is based on (498 live observations:
    old core right only 40-46%% of the time when the Setup Engine independently
    reads the opposite direction, vs 54-65%% when they agree). True only when a
    REAL, opposite-direction setup is found - fetch failures, no-setup reads,
    and agreement all fail open (never block)."""
    import setup_disagreement_observer  # deferred - avoids a hard import-order

    df = setup_disagreement_observer._fetch_df(symbol, client)
    if df is None:
        return False

    atr_abs = None
    try:
        if atr_percent:
            atr_abs = float(atr_percent) / 100.0 * float(entry_price)
    except (TypeError, ValueError):
        atr_abs = None

    try:
        setup = setup_engine.detect_setup(df, entry=entry_price, atr=atr_abs, volume_ratio=_safe_float(volume_ratio) or None)
    except Exception:
        return False
    if setup is None:
        return False

    return setup.get("direction") not in (None, position_side)


def _setup_engine_read(
    symbol: str,
    client,
    entry_price: float,
    atr_percent: Any,
    volume_ratio: Any,
    cached_setup: Any = None,
) -> Any:
    """2026-08-28: shared fetch-or-cache primitive behind both
    _setup_engine_confirms (below, exact-match) and main._coin_passes_
    confluence_gate (block-only-on-disagree - see that function's docstring
    for why the exact-match version was retrospectively rejected). Returns
    the raw detect_setup result dict, or None on any fetch/detect failure or
    genuine no-setup read - no direction interpretation here.

    `cached_setup`, when not None, is reused as-is instead of re-fetching -
    pass setup_disagreement_observer.observe_cycle's returned "setups" cache
    entry for this symbol so this and the passive observer share one
    detect_setup call per symbol per cycle rather than paying for a second
    klines fetch. A cache miss (symbol not in that cycle's "setups" dict,
    e.g. SETUP_DISAGREEMENT_OBSERVER_ENABLED=False) falls back to a fresh
    fetch here - correctness is unaffected either way, only per-cycle API cost."""
    if cached_setup is not None:
        return cached_setup

    import setup_disagreement_observer  # deferred - avoids a hard import-order

    df = setup_disagreement_observer._fetch_df(symbol, client)
    if df is None:
        return None

    atr_abs = None
    try:
        if atr_percent:
            atr_abs = float(atr_percent) / 100.0 * float(entry_price)
    except (TypeError, ValueError):
        atr_abs = None

    try:
        return setup_engine.detect_setup(df, entry=entry_price, atr=atr_abs, volume_ratio=_safe_float(volume_ratio) or None)
    except Exception:
        return None


def _setup_engine_confirms(
    symbol: str,
    client,
    position_side: str,
    entry_price: float,
    atr_percent: Any,
    volume_ratio: Any,
    cached_setup: Any = None,
) -> Any:
    """Exact-match confluence check - True only when the Setup Engine
    independently reads the SAME direction. Kept as a standalone, directly-
    tested primitive (used e.g. for setup_family tagging's "did it actually
    match" question), but NOT used as the entry-dispatch gate itself as of
    2026-08-28 - see main._coin_passes_confluence_gate's docstring for why a
    hard match requirement was retrospectively rejected (748 real historical
    trades: it would have rejected 93%% of volume for no measurable win-rate/
    PF improvement over doing nothing)."""
    setup = _setup_engine_read(symbol, client, entry_price, atr_percent, volume_ratio, cached_setup=cached_setup)
    if setup is None:
        return None
    if setup.get("direction") != position_side:
        return None
    return setup


def open_demo_trade(coin: Dict[str, Any], symbol_limits: Dict[str, Dict[str, Any]], client, manager=None, invert_side: bool = False) -> bool:
    """manager: the trade-store module to persist through - defaults to the real
    demo_trade_manager. 2026-08-16: main.py passes breakout_shadow_manager instead
    for BREAKOUT-regime coins (see BREAKOUT_DEMO_GATE_ENABLED) so those trades are
    simulated into their own fully separate file set for later study, without
    touching the real demo bankroll/stats at all - same open/manage/close logic,
    different ledger.

    invert_side: 2026-09-01, see INVERT_DEMO_SIGNAL_ENABLED in config.py - when
    True, opens the OPPOSITE of coin's signal instead. Only ever passed True for
    the primary demo book (main.py scopes it to manager_for_coin is None)."""
    import main  # deferred - see module docstring

    manager = manager or demo_trade_manager

    if not DEMO_TRADING_ENABLED:
        return False

    symbol = coin.get("symbol")
    if not symbol:
        return False

    if manager.get_active_trade(symbol):
        return False  # already have a paper position open on this symbol

    if main.symbol_in_sl_cooldown(symbol, manager.load_trade_log()):
        return False  # 2026-08-13: cooldown after a recent sl_hit close, see config

    if len(manager.list_active_trades() or {}) >= DEMO_MAX_OPEN_POSITIONS:
        return False  # hard cap on simultaneous demo positions

    try:
        market_price = main._extract_ticker_price(client.get_ticker(symbol))
    except Exception:
        market_price = None

    # 2026-08-13: mirrors the same fix in main.execute_open_action - always prefer
    # the fresh ticker price over the scan-time signal price, so entry/SL/TP all
    # anchor to the same number. Previously execution_entry_price kept the scan
    # price whenever it was within the 3% stale-entry tolerance, while SL/TP
    # (level_anchor_price below) always used market_price - a routine, silent
    # mismatch that corrupted the intended TP1_RR (found trades with RR to TP1 as
    # low as 0.10 across the demo history, entirely from this, not the signal).
    entry_price_f = _safe_float(coin.get("entry"))
    execution_entry_price = float(market_price) if market_price else entry_price_f
    if execution_entry_price <= 0:
        execution_entry_price = entry_price_f
    if execution_entry_price <= 0:
        return False

    virtual_balance = manager.get_virtual_balance(DEMO_STARTING_BALANCE_USD)
    if virtual_balance <= 0:
        return False

    signal = str(coin.get("signal") or "").upper()
    position_side = "LONG" if signal in ("LONG", "BUY") else "SHORT"

    # Same value as execution_entry_price now by construction - kept as its own
    # name only because _sanitize_sl_price's signature calls it "anchor_price".
    level_anchor_price = execution_entry_price
    signal_sl_price = main._sanitize_sl_price(position_side, level_anchor_price, coin.get("sl"), market_price)
    if signal_sl_price is None:
        return False  # a paper trade with no real stop level isn't useful data

    # 2026-08-17 DISAGREE gate - real demo book only, not breakout_shadow_manager
    # (that book exists specifically to keep observing BREAKOUT unfiltered).
    # 2026-09-07: also requires DEMO_CONFLUENCE_GATES_ENABLED - see that flag's
    # config.py comment / project_confluence_gate_audit_2026-09-07.md. False
    # lets demo re-observe candidates this gate would otherwise discard, so
    # the observation window can measure whether that's actually costing PF.
    if (
        SETUP_DISAGREEMENT_GATE_ENABLED
        and DEMO_CONFLUENCE_GATES_ENABLED
        and manager is demo_trade_manager
        and _setup_engine_disagrees(symbol, client, position_side, execution_entry_price, coin.get("atr"), coin.get("volume_ratio"))
    ):
        print(f"Demo trading: skip open for {symbol} - Setup Engine disagrees with {position_side}")
        return False

    # 2026-09-01: INVERT_DEMO_SIGNAL_ENABLED experiment (see config.py) - the
    # confluence gate already decided WHICH coins qualify (trend_following and
    # setup_engine agreeing on position_side); invert_side only flips WHICH side
    # we actually take on that already-qualified coin, applied here (after the
    # disagreement gate above, which deliberately still checked the ORIGINAL
    # position_side - inverting that check too would just re-require setup_engine
    # to agree with the inverted side, defeating the point of the experiment and
    # starving it of volume).
    #
    # BUG CAUGHT BY OWN TEST before this shipped: re-calling _sanitize_sl_price
    # with execution_side but the ORIGINAL coin.get("sl") does NOT mirror the
    # distance - that function treats an sl on the "wrong" side of anchor for
    # the given side as degenerate/invalid input and collapses it to the bare
    # minimum distance (MIN_SL_DISTANCE_PCT), silently producing a far tighter
    # stop than intended. The original coin["sl"] is below anchor (a LONG stop);
    # passed straight in with side="SHORT" it trips exactly that "sl <= anchor"
    # fallback. Fix: extract the magnitude from the ALREADY-sanitized original
    # signal_sl_price, mirror it onto the correct side of anchor first, THEN
    # sanitize - so _sanitize_sl_price sees valid input and just re-clamps
    # (a no-op here, since the distance is already within bounds) instead of
    # collapsing it.
    execution_side = position_side
    if invert_side:
        execution_side = "SHORT" if position_side == "LONG" else "LONG"
        dist = abs(level_anchor_price - signal_sl_price)
        mirrored_sl = level_anchor_price + dist if execution_side == "SHORT" else level_anchor_price - dist
        signal_sl_price = main._sanitize_sl_price(execution_side, level_anchor_price, mirrored_sl, market_price)
        if signal_sl_price is None:
            return False

    # 2026-08-14: Volatility-Adaptive Leverage & Risk Sizing (ТЗ v0.1), demo-only
    # per its own rollout plan (§9: pure functions -> offline backtest -> demo ->
    # weeks of observation -> real trades). Real trading (main.execute_open_action)
    # is completely untouched by this block - still fixed DEFAULT_LEVERAGE.
    #
    # 2026-08-16 BUG FIX: this used to size leverage off strategies.trend_
    # following.natural_sl_distance_pct(atr_percent, volume_ratio) - an ATR-only
    # ESTIMATE of what the stop "should" be - while the stop actually placed
    # above (signal_sl_price, clamped to [MIN_SL_DISTANCE_PCT,
    # MAX_SL_DISTANCE_PCT]) could land materially wider. When the real stop was
    # wider than the estimate leverage was calibrated to, the realized margin-
    # risk% on a stop-out blew straight past target_risk_pct - caught live via a
    # STABLE-USDT trade: natural estimate 1.90% -> leverage 22x targeting 42.8%
    # margin risk, but the real placed stop was 3.20% (the MAX_SL_DISTANCE_PCT
    # cap), so the actual risk was 3.20*22=70.4% - a stop-out that ate ~3x a
    # normal winning trade. Fixed by deriving the stop % leverage is sized
    # against from the SAME signal_sl_price that actually gets placed
    # (risk_sizing.natural_sl_distance_pct(entry, sl) - a plain entry/sl % that
    # already existed in risk_sizing.py for exactly this, just wasn't the one
    # wired in here), so leverage and the real risk can no longer diverge.
    final_score = _safe_float(coin.get("final_score"))

    computed_leverage = None
    natural_stop_pct = risk_sizing.natural_sl_distance_pct(level_anchor_price, signal_sl_price)
    target_risk_pct = None
    if natural_stop_pct and final_score > 0:
        target_risk_pct = risk_sizing.target_margin_risk_pct(
            final_score, FINAL_SCORE_TIER1, FINAL_SCORE_TIER2, FINAL_SCORE_TIER3
        )
        symbol_max_leverage = (symbol_limits.get(symbol) or {}).get("max_leverage") or DEMO_LEVERAGE
        computed_leverage = risk_sizing.recommended_leverage(natural_stop_pct, target_risk_pct, symbol_max_leverage)

    if computed_leverage:
        leverage = main.normalize_leverage(symbol, int(computed_leverage), symbol_limits)
    else:
        # Fallback to the old fixed-leverage behavior when entry_snapshot fields
        # needed for the calc above are missing (shouldn't happen in practice).
        leverage = main.normalize_leverage(symbol, DEMO_LEVERAGE, symbol_limits)

    # ТЗ §6 Variant A: margin is a fixed % of balance (DEMO_MARGIN_PERCENT),
    # notional/exposure flexes with whatever leverage came out above - a
    # volatile symbol that earns lower leverage gets a smaller position, not
    # the same exposure squeezed through more margin. Simpler and safer than
    # the old target-notional-compensation approach, and consistent with "risk
    # scales down when the stop has to be wider," the whole point of this ТЗ.
    margin_amount = virtual_balance * (DEMO_MARGIN_PERCENT / 100.0)
    notional = margin_amount * leverage
    quantity = main.normalize_quantity(symbol, notional / execution_entry_price, symbol_limits)
    if not quantity or quantity <= 0:
        return False

    tp_prices = main._build_rr_tp_prices(execution_side, level_anchor_price, signal_sl_price)
    tp_prices = main._enforce_min_tp1_distance(execution_side, level_anchor_price, tp_prices)
    if all(tp_prices.get(k) is None for k in ("tp1", "tp2", "tp3", "tp4")):
        raw_tp_prices = {k: coin.get(k) for k in ("tp1", "tp2", "tp3", "tp4")}
        tp_prices = main._build_distinct_tp_prices(execution_side, level_anchor_price, raw_tp_prices)
        tp_prices = main._enforce_min_tp1_distance(execution_side, level_anchor_price, tp_prices)

    tp_quantities = main.build_tp_quantities(symbol, quantity, symbol_limits)
    # Only TP1 is a fixed level to simulate a fill against - TP2 is the runner, managed
    # dynamically (ATR trailing stop + momentum-loss exit) once TP1 fills, see the
    # runner block below and check_demo_positions.
    tp_plan = {
        "tp1": {
            "price": tp_prices.get("tp1"),
            "quantity": float(tp_quantities.get("tp1") or 0.0),
            "executed": False,
        },
    }
    runner_meta = {
        "qty_initial": round(float(tp_quantities.get("tp2") or 0.0), 8),
        "price_anchor": tp_prices.get("tp2"),
        "trailing": {"active": False, "extreme_price": None, "stop_price": None, "last_update_at": 0.0},
        "momentum": {"last_check_at": 0.0, "snapshot": None},
    }

    tp1_price = tp_prices.get("tp1")
    if tp1_price:
        expected_net_profit = main.estimate_net_profit_at_target(execution_entry_price, tp1_price, quantity)
        if expected_net_profit < main.MIN_EXPECTED_NET_PROFIT_USDT:
            print(
                f"Demo trading (simulated): skip open for {symbol} - expected net profit "
                f"${expected_net_profit:.2f} below minimum ${main.MIN_EXPECTED_NET_PROFIT_USDT:.2f}"
            )
            return False

    manager.open_trade(
        symbol=symbol,
        side=execution_side,
        entry_price=execution_entry_price,
        quantity=quantity,
        stop_loss=signal_sl_price,
        take_profits={k: tp_prices.get(k) for k in ("tp1", "tp2", "tp3", "tp4")},
        leverage=leverage,
        margin=margin_amount,
        meta={
            "source": "BREAKOUT_SHADOW" if manager is not demo_trade_manager else "DEMO",
            "signal_reason": (f"[INVERTED] {coin.get('reason')}" if invert_side else coin.get("reason")),
            "signal_confidence": coin.get("confidence"),
            "strategy": coin.get("strategy_id"),
            "market_regime": coin.get("market_regime"),
            "tp_split_pcts": list(TP_SPLIT_PCTS),
            "tp_plan": tp_plan,
            "runner": runner_meta,
            "be_moved": False,
            # 2026-08-08 entry-quality Phase 1 - mirrors main.execute_open_action's
            # entry_snapshot (see that file for the full comment).
            "entry_snapshot": {
                "strategy_id": coin.get("strategy_id"),
                "market_regime": coin.get("market_regime"),
                "ema_trend": coin.get("ema_trend"),
                "rsi": coin.get("rsi"),
                "macd_hist": coin.get("macd_hist"),
                "volume_ratio": coin.get("volume_ratio"),
                "atr_percent": coin.get("atr"),
                # 2026-08-08 Positive Pattern Learning slice - mirrors main.py's
                # entry_snapshot (see that file for the full comment).
                "final_score": coin.get("final_score"),
                "confidence": coin.get("confidence"),
                "trust_score": coin.get("trust_score"),
                "manipulation_risk": coin.get("manipulation_risk"),
                "body_to_range": coin.get("body_to_range"),
                "wick_to_range": coin.get("wick_to_range"),
                "distance_to_ema20_pct": coin.get("distance_to_ema20_pct"),
                "range_position_pct": coin.get("range_position_pct"),
                # 2026-08-14 ТЗ v0.1 - recorded for the demo-vs-fixed-leverage
                # comparison in rollout step §9.4, not consumed by anything yet.
                "risk_sizing_natural_stop_pct": natural_stop_pct,
                "risk_sizing_target_risk_pct": target_risk_pct,
                "risk_sizing_leverage": leverage,
                # 2026-08-28: mirrors main.py's entry_snapshot - which setup family
                # the confluence gate confirmed this trade against.
                "setup_family": (coin.get("setup_confirmation") or {}).get("setup_family"),
                "structural_rr": (coin.get("setup_confirmation") or {}).get("structural_rr"),
                # 2026-09-07: set only when this trade only exists because
                # DEMO_CONFLUENCE_GATES_ENABLED=False let it through - see that
                # flag's config.py comment. None for every trade that would
                # have opened anyway under the normal gate - lets the
                # observation window compare the two populations separately.
                "gate_bypass_reason": coin.get("gate_bypass_reason"),
                # 2026-09-01: INVERT_DEMO_SIGNAL_ENABLED experiment - see config.py.
                # original_signal is what trend_following/confluence actually
                # confirmed; execution_side (side on the trade record) is what we
                # actually took, deliberately the opposite.
                "inverted": invert_side,
                "original_signal": position_side,
            },
        },
    )
    print(
        f"Demo trading (simulated): opened {symbol} {execution_side}"
        f"{' [INVERTED from ' + position_side + ']' if invert_side else ''} "
        f"qty={quantity} leverage={leverage}x "
        f"entry={execution_entry_price} sl={signal_sl_price} (virtual balance ${virtual_balance:.2f})"
    )
    return True


def check_demo_positions(client, manager=None) -> None:
    """Called on the same cadence as the real position-management checks. Compares
    each open paper position's stored SL/TP levels against the current real market
    price and simulates fills locally - no exchange call beyond a plain ticker read.

    manager: see open_demo_trade's docstring - defaults to the real demo ledger."""
    import main  # deferred - see module docstring

    manager = manager or demo_trade_manager

    active = manager.list_active_trades() or {}
    if not active:
        return

    for symbol, trade in list(active.items()):
        if not isinstance(trade, dict):
            continue

        try:
            market_price = main._extract_ticker_price(client.get_ticker(symbol))
        except Exception:
            market_price = None
        if not market_price:
            continue

        side = str(trade.get("side") or "").upper()
        position_side = "LONG" if side in ("LONG", "BUY") else "SHORT"
        stop_loss = _safe_float(trade.get("stop_loss"))
        entry_price = _safe_float(trade.get("entry_price"))
        meta = trade.get("meta") or {}
        # Once be_moved is True, stop_loss is the runner's stop (breakeven, then
        # ratcheted by the ATR trail) rather than the original signal SL - label a hit
        # here as the runner's own exit reason so it feeds the new runner stats
        # distinctly instead of being lumped in with genuine original-SL losses.
        in_runner_phase = bool(meta.get("be_moved"))

        sl_hit = False
        if stop_loss > 0:
            sl_hit = (market_price <= stop_loss) if position_side == "LONG" else (market_price >= stop_loss)

        if sl_hit:
            reason = "trailing_stop_hit" if in_runner_phase else "sl_hit"
            try:
                manager.close_trade(
                    symbol=symbol, exit_price=stop_loss, reason=reason,
                    close_meta={"sync": "demo_simulation"},
                )
                print(f"Demo trading (simulated): {reason} for {symbol} at {stop_loss}")
            except Exception as exc:
                print(f"Demo trading: failed to close {symbol} on {reason}: {exc}")
            continue

        if not in_runner_phase:
            # 2026-08-30 funding-aware timeout - see main.manage_funding_aware_timeout's
            # docstring and FUNDING_AWARE_TIMEOUT_ENABLED's config.py comment. Runs
            # ahead of the flat held-time/regime check below (same pre-TP1 population,
            # lower default threshold at 8h vs 24h) - that check is left unchanged as
            # a backstop for whenever this one is disabled or funding data is missing.
            if main.FUNDING_AWARE_TIMEOUT_ENABLED:
                try:
                    opened_dt = datetime.fromisoformat(str(trade.get("opened_at")).replace("Z", "+00:00"))
                    funding_held_hours = (datetime.now(UTC) - opened_dt).total_seconds() / 3600.0
                except Exception:
                    funding_held_hours = None
                if (
                    funding_held_hours is not None
                    and funding_held_hours >= main.FUNDING_AWARE_TIMEOUT_HOURS - (main.FUNDING_AWARE_CHECK_LEAD_MINUTES / 60.0)
                ):
                    funding_snapshot = main._refresh_funding_snapshot(
                        client, symbol, trade, update_trade_fn=manager.update_trade,
                    )
                    funding_reason = None
                    if funding_snapshot:
                        funding_reason = main._evaluate_funding_timing(
                            position_side, funding_snapshot.get("last_funding_rate") or 0.0,
                            funding_snapshot["next_funding_time"], funding_held_hours, time.time() * 1000.0,
                        )
                    if funding_reason:
                        try:
                            manager.close_trade(
                                symbol=symbol, exit_price=market_price, reason=funding_reason,
                                close_meta={
                                    "sync": "demo_funding_aware_timeout", "funding_snapshot": funding_snapshot,
                                    "held_hours": funding_held_hours,
                                },
                            )
                            print(f"Demo trading (simulated): funding-aware close for {symbol}: {funding_reason}")
                        except Exception as exc:
                            print(f"Demo trading: failed to close {symbol} on funding-aware timeout: {exc}")
                        continue

            try:
                opened_dt = datetime.fromisoformat(str(trade.get("opened_at")).replace("Z", "+00:00"))
                held_seconds = (datetime.now(UTC) - opened_dt).total_seconds()
            except Exception:
                held_seconds = None
            if held_seconds is not None and held_seconds >= main.MAX_HOLD_BEFORE_TP1_HOURS * 3600:
                snapshot = main._refresh_runner_indicator_snapshot(
                    client, symbol, trade, update_trade_fn=manager.update_trade,
                )
                regime = str((snapshot or {}).get("market_regime") or "")
                favorable_regime = "TREND_UP" if position_side == "LONG" else "TREND_DOWN"
                if regime != favorable_regime:
                    try:
                        manager.close_trade(
                            symbol=symbol, exit_price=market_price, reason="timeout_exit",
                            close_meta={"sync": "demo_stale_timeout", "snapshot": snapshot, "held_seconds": held_seconds},
                        )
                        print(
                            f"Demo trading (simulated): timeout exit for {symbol}: "
                            f"held {held_seconds / 3600:.1f}h, regime={regime or 'unknown'}"
                        )
                    except Exception as exc:
                        print(f"Demo trading: failed to close {symbol} on timeout exit: {exc}")
                    continue

            # 2026-08-28 "doom-stop" - see main.manage_doom_stop's docstring and
            # DOOM_STOP_ENABLED's config.py comment for the rationale/safety note.
            if main.DOOM_STOP_ENABLED and entry_price > 0:
                try:
                    opened_dt = datetime.fromisoformat(str(trade.get("opened_at")).replace("Z", "+00:00"))
                    doom_held_seconds = (datetime.now(UTC) - opened_dt).total_seconds()
                except Exception:
                    doom_held_seconds = None
                if doom_held_seconds is not None and doom_held_seconds >= main.DOOM_STOP_MIN_HOLD_SECONDS:
                    adverse_pct = (
                        (entry_price - market_price) / entry_price * 100.0
                        if position_side == "LONG"
                        else (market_price - entry_price) / entry_price * 100.0
                    )
                    if adverse_pct >= main.DOOM_STOP_LOSS_PCT:
                        doom_snapshot = main._refresh_runner_indicator_snapshot(
                            client, symbol, trade, update_trade_fn=manager.update_trade,
                        )
                        doom_ema20 = _safe_float((doom_snapshot or {}).get("ema20"))
                        doom_price = _safe_float((doom_snapshot or {}).get("price")) or market_price
                        if doom_ema20 > 0:
                            doom_buffer = doom_ema20 * (main.DOOM_STOP_EMA_BUFFER_PCT / 100.0)
                            wrong_side = (
                                (doom_price < doom_ema20 - doom_buffer)
                                if position_side == "LONG"
                                else (doom_price > doom_ema20 + doom_buffer)
                            )
                            if wrong_side:
                                try:
                                    manager.close_trade(
                                        symbol=symbol, exit_price=market_price, reason="doom_stop",
                                        close_meta={
                                            "sync": "demo_doom_stop", "snapshot": doom_snapshot,
                                            "adverse_pct": round(adverse_pct, 3), "held_seconds": doom_held_seconds,
                                        },
                                    )
                                    print(
                                        f"Demo trading (simulated): doom-stop exit for {symbol}: "
                                        f"{adverse_pct:.2f}% adverse, wrong side of EMA20"
                                    )
                                except Exception as exc:
                                    print(f"Demo trading: failed to close {symbol} on doom-stop: {exc}")
                                continue

        tp_plan = meta.get("tp_plan") or {}
        if not isinstance(tp_plan, dict) or not tp_plan:
            continue

        changed = False
        be_needed = False
        for tp_key in ("tp1",):
            item = tp_plan.get(tp_key)
            if not isinstance(item, dict) or item.get("executed"):
                continue

            tp_price = _safe_float(item.get("price"))
            tp_qty = _safe_float(item.get("quantity"))
            if tp_price <= 0 or tp_qty <= 0:
                continue

            triggered = (market_price >= tp_price) if position_side == "LONG" else (market_price <= tp_price)
            if not triggered:
                # Levels are ordered nearest-to-farthest - if this one hasn't been
                # reached yet, farther ones haven't either.
                break

            try:
                manager.log_partial_close(
                    symbol=symbol, exit_price=tp_price, quantity=tp_qty,
                    reason=f"{tp_key}_hit", close_meta={"sync": "demo_simulation"},
                )
                item["executed"] = True
                changed = True
                print(f"Demo trading (simulated): {tp_key.upper()} hit for {symbol} at {tp_price}")
                if tp_key == "tp1":
                    be_needed = True
            except Exception as exc:
                print(f"Demo trading: failed to log {tp_key} for {symbol}: {exc}")
                break

        if changed:
            meta["tp_plan"] = tp_plan
            try:
                manager.update_trade(symbol, {"meta": meta})
            except Exception as exc:
                print(f"Demo trading: failed to update {symbol} after TP fill: {exc}")

            if be_needed and not meta.get("be_moved"):
                try:
                    manager.move_stop_to_breakeven(symbol, round(entry_price, 6))
                    print(f"Demo trading (simulated): moved SL to breakeven for {symbol}")
                except Exception as exc:
                    print(f"Demo trading: failed to move breakeven for {symbol}: {exc}")

        refreshed = manager.get_active_trade(symbol)
        if not refreshed:
            continue

        remaining_qty = _safe_float(refreshed.get("quantity"))
        if remaining_qty <= 1e-9:
            manager.remove_active_trade(symbol)
            continue

        refreshed_meta = refreshed.get("meta") or {}
        if refreshed_meta.get("be_moved"):
            _manage_demo_runner(client, symbol, refreshed, position_side, market_price, remaining_qty, manager=manager)


def _manage_demo_runner(client, symbol: str, trade: Dict[str, Any], position_side: str, market_price: float, remaining_qty: float, manager=None) -> None:
    """Demo-side mirror of main.manage_runner_exits, without any exchange calls -
    just local dict updates via demo_trade_manager. Reuses the real side's pure
    decision helpers (_compute_trailing_stop_price/_momentum_lost) via the same
    deferred import main pattern this module already uses elsewhere.

    Only handles the momentum-loss check and the trailing ratchet - a trailing stop
    that's already been crossed is caught one level up, by check_demo_positions'
    own generic stop_loss-vs-market_price check (this function's stop_loss updates
    feed that same field), so there's no separate "already hit" branch needed here."""
    import main  # deferred - see module docstring

    manager = manager or demo_trade_manager

    meta = trade.get("meta") or {}
    runner = meta.get("runner") or {}
    trailing = runner.get("trailing") or {"active": False, "extreme_price": None, "stop_price": None, "last_update_at": 0.0}
    entry_price = _safe_float(trade.get("entry_price"))

    # 2026-08-08: dynamic (ATR + hold-time scaled) tolerance mirrors main.manage_runner_exits -
    # see main._runner_price_sanity_tolerance_pct for why the flat cap alone missed a real
    # pump (TUT-USDT).
    entry_snapshot = meta.get("entry_snapshot") or {}
    atr_percent_at_entry = _safe_float(entry_snapshot.get("atr_percent"))
    try:
        opened_dt = datetime.fromisoformat(str(trade.get("opened_at")).replace("Z", "+00:00"))
        hours_held = (datetime.now(UTC) - opened_dt).total_seconds() / 3600.0
    except Exception:
        hours_held = 0.0
    runner_price_tolerance_pct = main._runner_price_sanity_tolerance_pct(atr_percent_at_entry, hours_held)

    if not main._is_sane_runner_price(entry_price, market_price, runner_price_tolerance_pct):
        print(
            f"Demo trading: discarding implausible runner ticker price for {symbol} "
            f"({market_price} vs entry {entry_price}, tolerance {runner_price_tolerance_pct:.1f}%) - likely a bad exchange tick"
        )
        main._maybe_alert_implausible_runner_price(
            symbol, trade, entry_price, market_price, runner_price_tolerance_pct,
            update_trade_fn=manager.update_trade, is_demo=True,
            book="breakout_shadow" if manager is breakout_shadow_manager else "demo",
        )
        return

    snapshot = main._refresh_runner_indicator_snapshot(
        client, symbol, trade, update_trade_fn=manager.update_trade,
    )
    if snapshot and not main._is_sane_runner_price(entry_price, _safe_float(snapshot.get("price")), runner_price_tolerance_pct):
        print(
            f"Demo trading: discarding implausible runner snapshot price for {symbol} "
            f"({snapshot.get('price')} vs entry {entry_price}) - likely a bad exchange tick/candle"
        )
        snapshot = None
    if snapshot and not main._is_sane_runner_price(
        market_price, _safe_float(snapshot.get("price")), main.RUNNER_SNAPSHOT_TICKER_AGREEMENT_MAX_DEVIATION_PCT,
    ):
        print(
            f"Demo trading: discarding runner snapshot for {symbol} - klines price "
            f"{snapshot.get('price')} disagrees with live ticker {market_price}"
        )
        snapshot = None
    if snapshot:
        momentum_reason = main._check_momentum_exit_confirmed(runner, position_side, snapshot)
        if momentum_reason:
            try:
                manager.close_trade(
                    symbol=symbol, exit_price=_safe_float(snapshot.get("price")), quantity=remaining_qty,
                    reason=momentum_reason, close_meta={"sync": "demo_runner_exit", "snapshot": snapshot},
                )
                print(f"Demo trading (simulated): runner momentum exit for {symbol}: {momentum_reason}")
            except Exception as exc:
                print(f"Demo trading: failed to close {symbol} on momentum exit ({momentum_reason}): {exc}")
            return
        # Not confirmed yet (or momentum re-cleared) - runner's strike counter was
        # mutated above; falls through and gets persisted via meta["runner"] =
        # runner / demo_trade_manager.update_trade(...) below, same as before.

    extreme_price = _safe_float(trailing.get("extreme_price")) or market_price
    extreme_price = max(extreme_price, market_price) if position_side == "LONG" else min(extreme_price, market_price)
    trailing["extreme_price"] = extreme_price

    updates: Dict[str, Any] = {}
    atr = _safe_float((snapshot or {}).get("atr_raw"))
    if atr > 0:
        # 2026-08-28 family-tiered exits - mirrors main.manage_runner_exits.
        family_factor = 1.0
        if main.FAMILY_TIERED_EXITS_ENABLED:
            family_factor = main.FAMILY_TRAIL_ATR_MULTIPLIER_FACTOR.get(entry_snapshot.get("setup_family"), 1.0)
        candidate = main._compute_trailing_stop_price(
            position_side, extreme_price, atr, trail_multiplier=main.TRAIL_ATR_MULTIPLIER * family_factor,
        )
        current_stop = _safe_float(trade.get("stop_loss")) or None
        if main._is_more_favorable_stop(position_side, candidate, current_stop, entry_price):
            trailing["active"] = True
            trailing["stop_price"] = candidate
            updates["stop_loss"] = candidate

    runner["trailing"] = trailing
    meta["runner"] = runner
    updates["meta"] = meta
    manager.update_trade(symbol, updates)
