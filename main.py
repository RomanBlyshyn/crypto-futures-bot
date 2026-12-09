import math
import json
import os
import time
from datetime import UTC, datetime
from typing import Any, Dict, List, Optional

from ai import analyze_stop_loss, consult_final_score, get_ai_integration_status
from ai import log_ai_rejection, select_signals_with_ai
from bingx import BingX, BingXAPIError
from coin_memory import (
    append_sl_postmortem,
    ensure_memory_synced_once,
    get_symbol_insights,
    register_scan_batch,
    KNOWN_INDICATORS,
)
from config import (
    API_ORDER_BLOCK_COOLDOWN_SECONDS,
    BREAKOUT_DEMO_GATE_ENABLED,
    BTC_CORRELATION_OBSERVER_ENABLED,
    BTC_CORRELATION_OBSERVER_INTERVAL_HOURS,
    BTC_LAG_OBSERVER_ENABLED,
    BTC_LAG_POLL_SECONDS,
    BTC_LAG_MOVE_THRESHOLD_PCT,
    BTC_LAG_HORIZONS_SECONDS,
    BTC_LAG_WATCHLIST_SIZE,
    BTC_TREND_GATE_ENABLED,
    BE_STOP_MARKET_BUFFER_PCT,
    CALLBACK_MAX_AGE_SECONDS,
    CHAT_ID,
    CONFLUENCE_GATE_ENABLED,
    DEMO_CONFLUENCE_GATES_ENABLED,
    INVERT_DEMO_SIGNAL_ENABLED,
    ENTRY_QUALITY_GATE_ENABLED,
    ENTRY_QUALITY_LONG_MAX_ATR_PERCENT,
    DAILY_MAX_BOT_LOSS_USDT,
    DEFAULT_LEVERAGE,
    DEMO_FUNDING_RATE_PCT_PER_8H,
    DEMO_STARTING_BALANCE_USD,
    DEMO_TAKER_FEE_PCT,
    DOOM_STOP_ENABLED,
    DOOM_STOP_LOSS_PCT,
    DOOM_STOP_EMA_BUFFER_PCT,
    DOOM_STOP_MIN_HOLD_SECONDS,
    FAMILY_TIERED_EXITS_ENABLED,
    FAMILY_TRAIL_ATR_MULTIPLIER_FACTOR,
    LEARNING_ENGINE_ENABLED,
    LEARNING_BATCH_MIN_INTERVAL_SECONDS,
    LEARNING_BATCH_SIZE_WEEKEND,
    LEARNING_BATCH_TIME_BUDGET_SECONDS_WEEKEND,
    LEARNING_BATCH_MIN_INTERVAL_SECONDS_WEEKEND,
    RESEARCH_MODE_ENABLED,
    RS_STRATEGY_ENABLED,
    SETUP_DISAGREEMENT_OBSERVER_ENABLED,
    SETUP_DISAGREEMENT_GATE_ENABLED,
    MAX_ENTRY_DEVIATION_TO_OPEN_PCT,
    MAX_HOLD_BEFORE_TP1_HOURS,
    FUNDING_AWARE_TIMEOUT_ENABLED,
    FUNDING_AWARE_TIMEOUT_HOURS,
    FUNDING_AWARE_CHECK_LEAD_MINUTES,
    FUNDING_AWARE_CLOSE_BUFFER_MINUTES,
    FUNDING_AWARE_NEGLIGIBLE_RATE,
    FUNDING_CHECK_REFRESH_SECONDS,
    MIN_EXPECTED_NET_PROFIT_USDT,
    MIN_SL_DISTANCE_PCT,
    MAX_SL_DISTANCE_PCT,
    MAX_SIGNALS,
    MAX_TP_DISTANCE_PCT,
    MIN_TP1_DISTANCE_PCT,
    MIN_TP_GAP_PCT,
    FINAL_SCORE_TIER1,
    FINAL_SCORE_TIER2,
    FINAL_SCORE_TIER3,
    FINAL_SCORE_TIER_OFFSET_MIN,
    FINAL_SCORE_TIER_OFFSET_MAX,
    POSITION_SIZE_PERCENT,
    RISK_PER_TRADE,
    SCAN_INTERVAL,
    SUNDAY_MAX_SIGNALS,
    SYMBOL_SL_COOLDOWN_SECONDS,
    WEEKEND_TRADING_GATE_ENABLED,
    TP_SPLIT_PCTS,
    TP1_RR,
    TP2_RR,
    TRAIL_ATR_MULTIPLIER,
    TRAIL_UPDATE_MIN_INTERVAL_SECONDS,
    TRAIL_MIN_STOP_STEP_PCT,
    RUNNER_INDICATOR_REFRESH_SECONDS,
    MOMENTUM_EXIT_RSI_LONG_THRESHOLD,
    MOMENTUM_EXIT_RSI_SHORT_THRESHOLD,
    MOMENTUM_EXIT_MIN_VOLUME_RATIO,
    MOMENTUM_EXIT_EMA20_BUFFER_PCT,
    MOMENTUM_EXIT_CONFIRM_STRIKES,
    RUNNER_EXIT_PRICE_SANITY_MAX_DEVIATION_PCT,
    RUNNER_EXIT_PRICE_SANITY_MIN_DEVIATION_PCT,
    RUNNER_EXIT_PRICE_SANITY_CEILING_PCT,
    RUNNER_EXIT_PRICE_SANITY_ATR_MULTIPLIER,
    RUNNER_EXIT_PRICE_SANITY_FALLBACK_ATR_PCT,
    RUNNER_SNAPSHOT_TICKER_AGREEMENT_MAX_DEVIATION_PCT,
    IMPLAUSIBLE_RUNNER_PRICE_ALERT_INTERVAL_SECONDS,
    REAL_AUTONOMOUS_TRADING_ENABLED,
    REAL_MAX_OPEN_POSITIONS,
)
import breakout_shadow_manager
import btc_correlation_observer
import btc_lag_observer
import btc_trend_gate
import demo_engine
import demo_trade_manager
import learning_engine
import real_trading_state
import research_mode
import risk_sizing
import rs_engine
import setup_disagreement_observer
import scanner
import trading_calendar
from scanner import scan
from signal_manager import reset_symbol, should_send
from telegram_bot import (
    answer_callback_query,
    format_autonomous_open_message,
    format_message,
    get_updates,
    load_callback_payload,
    make_close_position_button,
    make_control_buttons,
    make_inline_buttons,
    make_stats_buttons,
    parse_callback_data,
    remove_callback_payload,
    send_message,
)
from trade_executor import TradeExecutor
from trade_manager import (
    add_trade,
    calculate_risk_metrics,
    close_trade,
    get_active_trade,
    list_active_trades,
    log_partial_close,
    log_skip,
    open_trade,
    remove_trade,
    summarize_trade_log,
    sync_positions,
    update_trade,
    load_trade_log,
)

# Keep scan throughput stable; callback polling runs before/after scan and in wait loop.
POLL_CALLBACKS_DURING_SCAN = False
PARTIAL_TP_CHECK_SECONDS = 2.0
ORDER_BLOCK_STATE_FILE = "order_block_state.json"
OPEN_FAILURE_STATE_FILE = "open_failures.json"
MAX_ENTRY_OUT_OF_ZONE_PCT = 1.8
MIN_AI_ENTRY_RECHECK_SCORE = 60.0
# 2026-08-07 core decision-flow fix: these bypasses used to key off raw
# confidence (a strategy-internal number) - now keyed off FinalScore instead,
# since confidence must stay strategy-internal and only FinalScore may gate a
# cross-module decision. Set comfortably above FINAL_SCORE_TIER1 (85) so only
# standout signals bypass these guards, matching the original bypasses' intent.
HIGH_SCORE_ENTRY_ZONE_BYPASS = 90.0
HIGH_SCORE_POSITION_GUARD_BYPASS = 92.0


def _ai_provider_ready() -> bool:
    status = get_ai_integration_status()
    return bool(status.get("ready"))


# 2026-08-21: edge-trigger state for _real_trading_paused's AI-unavailability
# print - a terminal message on every 15-minute cycle while broke would be
# noise; this prints once on the transition into/out of the halted state.
_ai_unavailable_halt_active = False


def _real_trading_paused() -> bool:
    """Gate for REAL_AUTONOMOUS_TRADING_ENABLED's autonomous dispatch only -
    demo trading never calls this (see project_known_issues.md's 2026-08-07
    "demo never depends on AI" entry, preserved here). Live AI-provider
    unavailability only (checked fresh every call, clears itself
    automatically - per the user's explicit choice, ANY unavailability halts
    new real opens, not just a billing-specific error). 2026-08-23: this used
    to also check a persisted drawdown-breach pause - removed per explicit
    user request, see real_trading_state.py's module docstring."""
    global _ai_unavailable_halt_active

    ai_ready = _ai_provider_ready()
    if not ai_ready and not _ai_unavailable_halt_active:
        _ai_unavailable_halt_active = True
        print("REAL TRADING PAUSED: AI provider unavailable - new autonomous real opens halted until it recovers.")
    elif ai_ready and _ai_unavailable_halt_active:
        _ai_unavailable_halt_active = False
        print("Real trading resumed: AI provider available again.")

    return not ai_ready


def _dispatch_autonomous_real_open(executor: TradeExecutor, coin: Dict[str, Any], account_info: Dict[str, Any], symbol_limits: Dict[str, Dict[str, Any]]) -> None:
    """2026-08-21: autonomous counterpart to the manual "Відкрити" Telegram
    click - see REAL_AUTONOMOUS_TRADING_ENABLED in config.py. While paused
    (drawdown or AI-unavailable), the candidate is discarded entirely - no
    open, no log, no message sent anywhere - per the user's explicit ask, not
    queued for later. On a successful open, notifies via Telegram using the
    actually-placed trade record (never the pre-execution estimate)."""
    symbol = coin.get("symbol")
    if _real_trading_paused():
        return

    try:
        opened = execute_open_action(executor, coin, account_info, symbol_limits)
    except Exception as exc:
        print(f"Warning: autonomous real open failed for {symbol}: {exc}")
        return

    if not opened:
        return

    trade = get_active_trade(symbol)
    if trade:
        try:
            send_message(format_autonomous_open_message(trade))
        except Exception as exc:
            print(f"Warning: failed to send autonomous-open notification for {symbol}: {exc}")
    add_trade(coin)


def _capture_real_starting_deposit(account_info: Dict[str, Any]) -> None:
    """Called once per scan cycle - lazily records the first live real balance
    ever seen as /stats real's ROI reference point (real_trading_state.py).
    2026-08-23: this used to also enforce a drawdown-pause circuit breaker
    here - removed per explicit user request, see real_trading_state.py's
    module docstring. A no-op once starting_deposit is already captured."""
    if not REAL_AUTONOMOUS_TRADING_ENABLED:
        return
    try:
        balance = _safe_float(account_info.get("account_balance"))
        real_trading_state.capture_starting_deposit(balance)
    except Exception as exc:
        print(f"Warning: failed to capture real starting deposit: {exc}")


def _check_weekend_trading_transition() -> None:
    """2026-08-23: trading_calendar.check_transition() only returns non-None on
    an actual open<->closed edge (same one-alert-per-transition idiom as the
    drawdown check above), so this is safe to call from both the once-per-scan
    cycle and the idle-wait loop's throttled tick without spamming Telegram.

    2026-08-29: still calls check_transition() even while WEEKEND_TRADING_GATE_
    ENABLED=False, so trading_calendar_state.json's own open/closed tracking
    stays current for whenever the gate is turned back on - only the Telegram
    announcement is skipped, since "нові позиції не відкриваються" would be a
    lie while the gate itself isn't actually pausing anything."""
    try:
        transition = trading_calendar.check_transition()
    except Exception as exc:
        print(f"Warning: weekend trading-calendar check failed: {exc}")
        return

    if not WEEKEND_TRADING_GATE_ENABLED:
        return

    if transition == "closed":
        text = (
            "🔴 <b>ТОРГІВЛЯ ЗАКРИТА НА ВИХІДНІ</b>\n"
            "Нові позиції (демо і реал) не відкриваються до понеділка 09:30 (US). "
            "Відкриті позиції керуються як завжди."
        )
    elif transition == "open":
        text = "🟢 <b>ТОРГІВЛЯ ВІДКРИТА</b>\nБот знову відкриває нові позиції."
    else:
        return

    try:
        send_message(text)
    except Exception as exc:
        print(f"Warning: failed to send weekend trading-window alert: {exc}")


def _is_telegram_test_relax_active() -> bool:
    enabled = str(os.getenv("TELEGRAM_TEST_RELAX_ENABLED", "false")).lower() in ("1", "true", "yes")
    if not enabled:
        return False

    raw_until = str(os.getenv("TELEGRAM_TEST_RELAX_UNTIL_TS", "") or "").strip()
    if not raw_until:
        return False

    try:
        until_ts = int(raw_until)
    except Exception:
        return False

    return int(time.time()) < until_ts


def _telegram_test_relax_remaining_minutes() -> int:
    raw_until = str(os.getenv("TELEGRAM_TEST_RELAX_UNTIL_TS", "") or "").strip()
    if not raw_until:
        return 0
    try:
        until_ts = int(raw_until)
    except Exception:
        return 0
    remaining = max(until_ts - int(time.time()), 0)
    return int(math.ceil(remaining / 60.0)) if remaining > 0 else 0


def _extract_trade_event_source(entry: Dict[str, Any]) -> str:
    source = entry.get("source")
    if source:
        return str(source)
    meta = entry.get("meta") if isinstance(entry.get("meta"), dict) else {}
    return str(meta.get("source") or "")


def _safety_guard_status() -> Dict[str, Any]:
    """2026-08-27: the consecutive-losses half of this guard
    (MAX_CONSECUTIVE_BOT_LOSSES, auto-blocking new opens after N losses in a
    row) was removed per explicit user request - replaced with a fully
    manual pause the user triggers themselves via Telegram (real_trading_
    state.is_paused/demo_trade_manager.is_paused, "Зупинити нові позиції"
    button), same reasoning as the earlier drawdown-pause removal: a fixed
    streak count is just as arbitrary a threshold as a fixed drawdown %. The
    daily bot-loss cap (DAILY_MAX_BOT_LOSS_USDT) is untouched - not part of
    this request."""
    log = load_trade_log()
    if not isinstance(log, list):
        log = []

    today = datetime.now(UTC).date().isoformat()
    daily_bot_realized_pnl = 0.0

    for entry in log:
        if not isinstance(entry, dict):
            continue
        event = str(entry.get("event") or "")
        source = _extract_trade_event_source(entry)
        ts = str(entry.get("timestamp") or "")

        if source != "BOT_RECOMMENDED":
            continue

        if event in ("close", "partial_close") and ts.startswith(today):
            daily_bot_realized_pnl += _safe_float(entry.get("profit"))

    blocked_reasons = []
    if daily_bot_realized_pnl <= -abs(float(DAILY_MAX_BOT_LOSS_USDT)):
        blocked_reasons.append(
            f"daily bot PnL {daily_bot_realized_pnl:.2f} <= -{abs(float(DAILY_MAX_BOT_LOSS_USDT)):.2f}"
        )

    return {
        "blocked": bool(blocked_reasons),
        "daily_bot_realized_pnl": round(daily_bot_realized_pnl, 6),
        "reason": "; ".join(blocked_reasons),
    }


def _dynamic_tier_offset(perf_stats: Dict[str, Any]) -> float:
    """Same adaptive intent as the old _dynamic_edge_threshold - recent bot win-rate/PnL
    shifts all three Final Score tier boundaries together instead of one edge number."""
    offset = 0.0
    events = int(perf_stats.get("bot_realized_events") or 0)
    bot_wr = _safe_float(perf_stats.get("bot_win_rate"))
    bot_pnl = _safe_float(perf_stats.get("bot_realized_profit_usdt"))

    if events >= 12:
        if bot_pnl < 0:
            offset += 3.0
        if bot_wr < 45.0:
            offset += 3.0
        elif bot_wr < 52.0:
            offset += 1.0
        elif bot_wr > 58.0 and bot_pnl > 0:
            offset -= 3.0

    return max(FINAL_SCORE_TIER_OFFSET_MIN, min(FINAL_SCORE_TIER_OFFSET_MAX, offset))


def _run_research_mode_cycle(
    scored_coins: List[Dict[str, Any]],
    tier1_threshold: Optional[float] = None,
    tier2_threshold: Optional[float] = None,
    tier3_threshold: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Market Research Engine (2026-08-10 ТЗ) Research Mode entry point - purely
    additive, passive knowledge accumulation (spec section 11/15: a pattern must
    prove itself before it can gate anything). Runs on every scored coin
    regardless of tier so "no trade" states still become learning examples; never
    reads from or writes to tier_offset/tier thresholds/demo-open decisions.
    Extracted as its own function (rather than inlined in main()) purely so it's
    unit-testable without spinning up the whole scan/telegram/exchange loop.

    tier*_threshold are forwarded only so research_mode can log a FinalScore-vs-
    Research shadow comparison (2026-08-10 user review's recommended next step:
    run Research in parallel and compare before ever letting it gate a trade) -
    they are read-only here, never written back to."""
    if not RESEARCH_MODE_ENABLED:
        return None
    try:
        return research_mode.observe_cycle(scored_coins, tier1_threshold, tier2_threshold, tier3_threshold)
    except Exception as exc:
        print(f"Research mode warning: {exc}")
        return None


def _demo_manager_for_coin(coin: Dict[str, Any]):
    """2026-08-16: BREAKOUT confirmed a consistent net loser across two
    independent samples (see BREAKOUT_DEMO_GATE_ENABLED's config.py comment).
    While the gate is on, a BREAKOUT-regime coin's demo mirror is diverted to
    breakout_shadow_manager's fully separate ledger instead of the real demo
    book - same open/manage/close logic (demo_engine.py is regime-agnostic),
    different file set, so the pattern can still be studied without spending
    real demo balance. Returns None (demo_engine's own default) for every
    other regime."""
    if BREAKOUT_DEMO_GATE_ENABLED and str(coin.get("market_regime") or "").upper() == "BREAKOUT":
        return breakout_shadow_manager
    return None


def _run_setup_disagreement_cycle(scored_coins: List[Dict[str, Any]], exchange_client) -> Optional[Dict[str, int]]:
    """2026-08-15 Setup Engine retrospective audit follow-up - passive
    OLD_DIRECTION x SETUP_DIRECTION observation collection (see
    setup_disagreement_observer.py's module docstring). Same "never touches
    a trade decision" contract as _run_research_mode_cycle above; separate
    function/flag so either can be killed independently."""
    if not SETUP_DISAGREEMENT_OBSERVER_ENABLED:
        return None
    try:
        return setup_disagreement_observer.observe_cycle(scored_coins, exchange_client)
    except Exception as exc:
        print(f"Setup disagreement observer warning: {exc}")
        return None


def _coin_signal_is_long(coin: Dict[str, Any]) -> bool:
    """Same signal->position_side resolution used at every other dispatch/open
    site (demo_engine.open_demo_trade, _maybe_dispatch_real) - extracted here
    as a standalone, testable predicate."""
    signal = str(coin.get("signal") or "").upper()
    return signal in ("LONG", "BUY")


def _coin_fails_entry_quality(coin: Dict[str, Any]) -> bool:
    """2026-09-02 - see ENTRY_QUALITY_GATE_ENABLED in config.py. Per-side entry
    quality check, NOT a blanket direction ban (an earlier same-day version of
    this gate blocked all LONG - corrected after the user pointed out that's
    the same blunt-binary mistake as INVERT_DEMO_SIGNAL_ENABLED, just aimed
    the other way). LONG is only blocked above a volatility threshold (its one
    factor with a big-n, monotonic, empirically-validated split); SHORT is
    never blocked here today - see config.py's comment for the SHORT lead
    (trust_score) that's observed but not yet gated on thin n."""
    if not _coin_signal_is_long(coin):
        return False
    atr_percent = _safe_float(coin.get("atr"))
    return atr_percent > 0 and atr_percent > ENTRY_QUALITY_LONG_MAX_ATR_PERCENT


def _coin_passes_confluence_gate(coin: Dict[str, Any], setup_confluence_cache: Dict[str, Any], client) -> Optional[Dict[str, Any]]:
    """2026-08-28 - the primary entry-dispatch decision replacing final_score/tier
    thresholds, see CONFLUENCE_GATE_ENABLED in config.py for the evidence.

    2026-08-28: first shipped as an EXACT-MATCH requirement, then corrected the
    same day to "block only on active disagreement" after a PF-based retrospective
    on 748 trades found a hard match retained only 6.6% of volume for barely any
    PF gain over doing nothing.

    2026-08-31 REVERTED back to a hard match, on new evidence that PF-based
    retrospectives couldn't see: directional hit-rate (does price simply end up on
    the signaled side at fixed horizons, ignoring our own SL/TP/timeout machinery
    entirely) for the full unfiltered population was BELOW a coinflip and getting
    worse with time - 44.8%/37.4%/40.0%/32.6% at 1h/4h/8h/24h across 310 real
    trades. The same check restricted to the 24/310 trades where Setup Engine
    independently read the SAME direction: 70.8%/62.5%/62.5%/54.2% - consistently
    above coinflip at every horizon, not a single lucky point. The PF retrospective
    that justified the 08-28 correction never measured this - it only checked
    whether reaching our OWN R-multiple targets was more common, not whether the
    underlying directional call was actually better than noise. It wasn't, for the
    unfiltered population. Trades volume down to ~7-8% of what the disagreement-
    only gate allowed, deliberately - see config.py's comment for the tradeoff.

    Returns: the confirming setup dict when the Setup Engine independently read
    the SAME direction (used for setup_family/structural_rr tagging and now the
    entry decision itself); None otherwise - no read, a fetch failure, no setup
    found, or an opposite-direction read all block equally now, there is no
    longer a distinct "pass without a match" case. Stashes the result (or None)
    onto coin["setup_confirmation"] so entry_snapshot tagging in execute_open_
    action/open_demo_trade never needs to recompute detect_setup for the same
    candidate.

    A standalone module-level function (not inlined into the scan loop, not a
    nested closure like _maybe_dispatch_real/_maybe_open_demo) specifically so it
    has a real unit-test seam - a fake client and/or a pre-populated
    setup_confluence_cache - rather than relying solely on source-inspection."""
    symbol = coin.get("symbol")
    signal = str(coin.get("signal") or "").upper()
    position_side = "LONG" if signal in ("LONG", "BUY") else "SHORT"
    setup = demo_engine._setup_engine_read(
        symbol, client, _safe_float(coin.get("entry")),
        coin.get("atr"), coin.get("volume_ratio"),
        cached_setup=setup_confluence_cache.get(symbol),
    )
    matching = setup if (setup and setup.get("direction") == position_side) else None
    coin["setup_confirmation"] = matching
    return matching


def _run_btc_correlation_cycle(coins: List[Dict[str, Any]], exchange_client) -> Optional[Dict[str, Any]]:
    """2026-08-19 follow-up to the SHORT x TREND_DOWN sl_hit cluster that
    coincided with a sharp BTC rally - passive, throttled re-check of whether
    each scanned symbol's correlation to BTC/ETH is a stable property or a
    one-off artifact (see btc_correlation_observer.py's module docstring).
    Internally throttled to BTC_CORRELATION_OBSERVER_INTERVAL_HOURS - most
    calls are a no-op. Never touches a trade decision."""
    if not BTC_CORRELATION_OBSERVER_ENABLED:
        return None
    symbols = [c.get("symbol") for c in coins if c.get("symbol")]
    try:
        return btc_correlation_observer.run_observation_cycle(
            symbols, exchange_client, BTC_CORRELATION_OBSERVER_INTERVAL_HOURS,
        )
    except Exception as exc:
        print(f"BTC correlation observer warning: {exc}")
        return None


def _regime_alignment_score(market_regime: str, signal: str) -> float:
    is_long = signal in ("LONG", "BUY")
    if market_regime == "TREND_UP":
        return 20.0 if is_long else 4.0
    if market_regime == "TREND_DOWN":
        return 20.0 if not is_long else 4.0
    if market_regime == "BREAKOUT":
        return 16.0
    if market_regime == "RANGE":
        return 10.0
    if market_regime == "HIGH_VOLATILITY":
        return 12.0
    if market_regime == "LOW_VOLATILITY":
        return 8.0
    return 10.0


def _momentum_score(coin: Dict[str, Any]) -> float:
    is_long = str(coin.get("signal") or "").upper() in ("LONG", "BUY")
    rsi = _safe_float(coin.get("rsi"))
    macd_hist = _safe_float(coin.get("macd_hist"))
    volume_ratio = _safe_float(coin.get("volume_ratio"))

    agree = 0
    if is_long:
        agree += rsi > 50.0
        agree += macd_hist > 0.0
    else:
        agree += rsi < 50.0
        agree += macd_hist < 0.0
    agree += volume_ratio > 1.0

    return {3: 15.0, 2: 9.0, 1: 3.0, 0: -5.0}[agree]


def _volume_score(volume_ratio: float) -> float:
    if volume_ratio >= 1.8:
        return 8.0
    if volume_ratio >= 1.0:
        return 3.0
    return -5.0


def _rr_score(rr: float) -> float:
    """Brackets recalibrated 2026-08-07 against the real achievable range: `rr` is
    constructed as `TP2_RR * tp_boost` with `tp_boost` hard-clamped to [0.85, 1.20]
    (strategies/trend_following.py:calculate_trade_levels), so rr can mathematically
    never leave ~[1.7, 2.4] under the current TP architecture. The old `rr > 3.0 -> 10`
    bracket was dead code (confirmed live: max rr observed across 116 real signals was
    exactly 2.4) - real setups landing at rr>=2.0 always capped at the same 7.0 with no
    differentiation above it. rr>=2.0 stays 7.0 (the single most common real case) and
    everything below is unchanged - only resolution above 2.0 was added."""
    if rr >= 2.3:
        return 10.0
    if rr >= 2.1:
        return 8.5
    if rr >= 2.0:
        return 7.0
    if rr >= 1.85:
        return 5.5
    if rr >= 1.7:
        return 4.0
    if rr >= 1.3:
        return 1.0
    return -10.0


def _trust_score_component(trust_score: float) -> float:
    if trust_score > 80.0:
        return 5.0
    if trust_score >= 60.0:
        return 2.0
    if trust_score >= 40.0:
        return 0.0
    if trust_score >= 20.0:
        return -4.0
    return -8.0


def _liquidity_score(coin: Dict[str, Any]) -> float:
    # No open-interest feed exists (scan_symbol hardcodes it to None) - proxy liquidity
    # via typical per-candle USD volume already computed at scan time.
    notional = _safe_float(coin.get("vol_ma20")) * _safe_float(coin.get("price"))
    if notional > 250_000.0:
        return 5.0
    if notional >= 50_000.0:
        return 2.0
    return -3.0


def _manipulation_penalty(manipulation_risk: float) -> float:
    if manipulation_risk < 20.0:
        return 0.0
    if manipulation_risk < 40.0:
        return -2.0
    if manipulation_risk < 60.0:
        return -5.0
    return -10.0


def _memory_score(coin: Dict[str, Any]) -> float:
    """CoinMemory's contribution to the one Final Score - ported from ai.py's old
    `_experience_score` (2026-08-07 single-source-of-truth rewrite: CoinMemory feeds
    the score, it no longer makes its own independent approve/reject call). The two
    "poor historical expectancy" conditions that used to hard-reject unconditionally
    are now a strong penalty instead - same reasoning."""
    insights = coin.get("memory_insights")
    if not isinstance(insights, dict) or not insights.get("known"):
        return 0.0

    realized = int(insights.get("realized_events") or 0)
    if realized < 4:
        return 0.0

    trust = _safe_float(insights.get("trust_score"))
    win_rate = _safe_float(insights.get("win_rate"))
    sl_rate = _safe_float(insights.get("sl_hit_rate_pct"))
    tp2_rate = _safe_float(insights.get("tp2_hit_rate_pct"))
    tags = [str(tag).strip().lower() for tag in (insights.get("behavior_tags") or [])]
    manipulation_risk = _safe_float(coin.get("manipulation_risk"))

    score = 0.0
    if trust >= 75.0:
        score += 6.0
    elif trust <= 40.0:
        score -= 8.0

    if realized >= 10:
        if win_rate >= 58.0:
            score += 6.0
        elif win_rate <= 35.0:
            score -= 10.0

        if sl_rate >= 50.0:
            score -= 8.0
        elif sl_rate <= 28.0:
            score += 4.0

        if tp2_rate >= 40.0:
            score += 4.0

    if "маніпулятивна" in tags and manipulation_risk >= 60.0:
        score -= 8.0

    if realized >= 12 and win_rate <= 28.0 and sl_rate >= 55.0:
        score -= 15.0
    if realized >= 10 and trust <= 32.0 and sl_rate >= 60.0:
        score -= 15.0

    return score


def _compute_final_score(
    coin: Dict[str, Any],
    perf_stats: Dict[str, Any],
    ai_review: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Single continuous Final Score replacing the old independent hard filters
    (confidence/RR/volume/volatility/manipulation/trust) - a weak metric on one
    dimension no longer rejects the signal outright, it only pulls the score down.
    `ai_review` is optional so callers can compute a provisional score (without the
    AI term) to decide which candidates are even worth an AI call."""
    confidence = _safe_float(coin.get("confidence"))
    signal = str(coin.get("signal") or "").upper()
    market_regime = str(coin.get("market_regime") or "")
    rr = _safe_float(coin.get("rr"))
    volume_ratio = _safe_float(coin.get("volume_ratio"))
    trust_score = _safe_float(coin.get("trust_score"))
    manipulation_risk = _safe_float(coin.get("manipulation_risk"))

    components: Dict[str, float] = {
        "confidence": round(confidence * 0.35, 2),
        "market_regime": _regime_alignment_score(market_regime, signal),
        "momentum": _momentum_score(coin),
        "volume": _volume_score(volume_ratio),
        "rr": _rr_score(rr),
        "trust": _trust_score_component(trust_score),
        "liquidity": _liquidity_score(coin),
        "manipulation": _manipulation_penalty(manipulation_risk),
        "memory": _memory_score(coin),
    }

    bot_wr = _safe_float(perf_stats.get("bot_win_rate"))
    bot_pnl = _safe_float(perf_stats.get("bot_realized_profit_usdt"))
    if bot_wr >= 56.0 and bot_pnl > 0:
        components["bot_performance"] = 2.0
    elif bot_wr < 48.0 or bot_pnl < 0:
        components["bot_performance"] = -2.0
    else:
        components["bot_performance"] = 0.0

    if ai_review is not None:
        # consult_final_score's verdict is already mapped to a deterministic point
        # value (+8/+5/0/-5/-10) in ai.py - never a model-invented number.
        components["ai"] = _safe_float(ai_review.get("delta"))

    total = max(-30.0, min(100.0, sum(components.values())))
    return {"score": round(total, 2), "components": components}


_SCORE_COMPONENT_LABELS = {
    "confidence": "Strategy",
    "market_regime": "Market Regime",
    "momentum": "Momentum",
    "volume": "Volume",
    "rr": "RR",
    "trust": "Trust",
    "liquidity": "Liquidity",
    "manipulation": "Manipulation",
    "memory": "Memory",
    "bot_performance": "Bot Performance",
    "ai": "AI",
}
_DECISION_LABELS = {"tier1_send": "Send", "skip": "Reject"}


def _log_final_score_breakdown(
    coin: Dict[str, Any],
    final_score_result: Dict[str, Any],
    decision: Optional[str] = None,
    reason: Optional[str] = None,
) -> None:
    """Per-ТЗ §7 logging - every component's contribution, the AI verdict (once known),
    the final decision and the reason. `decision=None` is the compact one-line form used
    for the initial per-scan pass over every coin (hundreds of these per cycle, avoid
    flooding the console); the full multi-line breakdown only prints at an actual
    send/reject decision point."""
    score = _safe_float(final_score_result.get("score"))
    if decision is None:
        print(
            f"{coin['symbol']:20}"
            f"{coin['signal']:7}"
            f"{coin['trend']:6}"
            f"Score:{coin['confidence']:3}   "
            f"RR:{coin['rr']:4} "
            f"Trust:{int(coin.get('trust_score') or 50):3} "
            f"FinalScore:{score:6.2f}"
            f"{'  [AI portfolio pick]' if coin.get('ai_portfolio_pick') else ''}"
        )
        return

    components = final_score_result.get("components") or {}
    lines = [str(coin.get("symbol") or "")]
    for key, value in components.items():
        label = _SCORE_COMPONENT_LABELS.get(key, key)
        lines.append(f"{label}: {_safe_float(value):+.1f}")
    ai_strategic_adjustment = _safe_float(coin.get("ai_strategic_adjustment"))
    if ai_strategic_adjustment:
        lines.append(f"AI Strategic Review adj (in confidence): {ai_strategic_adjustment:+.1f}")
    lines.append(f"FinalScore: {score:.2f}")
    lines.append(f"Decision: {_DECISION_LABELS.get(decision, decision)}")
    if reason:
        lines.append("Reason:")
        lines.append(reason)
    print("\n".join(lines))


def _load_order_blocks() -> Dict[str, int]:
    if not os.path.exists(ORDER_BLOCK_STATE_FILE):
        return {}
    try:
        with open(ORDER_BLOCK_STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict):
                return {str(k): int(v) for k, v in data.items()}
    except Exception:
        pass
    return {}


def _save_order_blocks(blocks: Dict[str, int]) -> None:
    with open(ORDER_BLOCK_STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(blocks, f, indent=2, ensure_ascii=False)


def _prune_expired_order_blocks(blocks: Dict[str, int]) -> Dict[str, int]:
    now_ts = int(time.time())
    return {symbol: until for symbol, until in blocks.items() if int(until) > now_ts}


def _load_open_failures() -> Dict[str, Any]:
    if not os.path.exists(OPEN_FAILURE_STATE_FILE):
        return {}
    try:
        with open(OPEN_FAILURE_STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def _save_open_failures(payload: Dict[str, Any]) -> None:
    with open(OPEN_FAILURE_STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _record_open_failure(symbol: str, coin: Dict[str, Any], stage: str, reason: str) -> None:
    if not symbol:
        return
    failures = _load_open_failures()
    failures[symbol] = {
        "timestamp": int(time.time()),
        "signal": str(coin.get("signal") or ""),
        "stage": stage,
        "reason": str(reason or "")[:500],
        "entry": coin.get("entry"),
        "entry_min": coin.get("entry_min"),
        "entry_max": coin.get("entry_max"),
        "confidence": coin.get("confidence"),
        "rr": coin.get("rr"),
        "trust_score": coin.get("trust_score"),
    }
    _save_open_failures(failures)


def _clear_open_failure(symbol: str) -> None:
    if not symbol:
        return
    failures = _load_open_failures()
    if symbol in failures:
        del failures[symbol]
        _save_open_failures(failures)


def _get_recent_open_failure(symbol: str, signal: str, max_age_seconds: int = 12 * 60 * 60) -> Optional[Dict[str, Any]]:
    failures = _load_open_failures()
    item = failures.get(symbol)
    if not isinstance(item, dict):
        return None

    ts = int(item.get("timestamp") or 0)
    if ts <= 0:
        return None
    if (int(time.time()) - ts) > max_age_seconds:
        return None

    last_signal = str(item.get("signal") or "")
    if signal and last_signal and signal != last_signal:
        return None
    return item


def is_symbol_order_blocked(symbol: str) -> bool:
    blocks = _prune_expired_order_blocks(_load_order_blocks())
    _save_order_blocks(blocks)
    return symbol in blocks


def block_symbol_orders(symbol: str, reason: str = "") -> None:
    blocks = _prune_expired_order_blocks(_load_order_blocks())
    already_blocked = symbol in blocks
    until = int(time.time()) + int(API_ORDER_BLOCK_COOLDOWN_SECONDS)
    blocks[symbol] = until
    _save_order_blocks(blocks)
    if already_blocked:
        return

    mins = max(int(API_ORDER_BLOCK_COOLDOWN_SECONDS // 60), 1)
    print(f"{symbol}: API orders temporarily disabled by exchange, cooldown ~{mins} min")


def extract_account_info(balance_data: Any, positions_data: Any) -> Dict[str, Any]:
    if isinstance(balance_data, list):
        # BingX v3 balance may return a list of assets; prefer USDT row.
        usdt_row = next(
            (item for item in balance_data if isinstance(item, dict) and item.get("asset") == "USDT"),
            None,
        )
        balance_data = usdt_row or (balance_data[0] if balance_data and isinstance(balance_data[0], dict) else {})
    elif not isinstance(balance_data, dict):
        balance_data = {}
    if not isinstance(positions_data, list):
        positions_data = positions_data.get("positions") if isinstance(positions_data, dict) else []
        if positions_data is None:
            positions_data = []

    open_trades_count = len(positions_data) if isinstance(positions_data, list) else 0
    free_margin = (
        balance_data.get("availableBalance")
        or balance_data.get("freeMargin")
        or balance_data.get("available_balance")
        or balance_data.get("availableMargin")
    )
    account_balance = (
        balance_data.get("totalEquity")
        or balance_data.get("equity")
        or balance_data.get("balance")
    )
    cross_margin = (
        balance_data.get("crossMargin")
        or balance_data.get("marginBalance")
        or balance_data.get("margin_balance")
        or balance_data.get("margin")
    )

    return {
        "open_trades_count": open_trades_count,
        "free_margin": free_margin,
        "account_balance": account_balance,
        "cross_margin": cross_margin,
        "raw_balance_data": balance_data,
        "raw_positions_data": positions_data,
    }


def build_symbol_leverage_limits(client: BingX) -> Dict[str, Dict[str, Any]]:
    limits: Dict[str, Dict[str, Any]] = {}
    try:
        symbols = client.get_symbols()
    except Exception as exc:
        print(f"Warning: failed to fetch symbol metadata: {exc}")
        return limits

    if isinstance(symbols, dict):
        symbols = symbols.get("data") or []

    for item in symbols:
        symbol = item.get("symbol")
        if not symbol:
            continue
        max_leverage = item.get("maxLeverage") or item.get("max_leverage") or item.get("leverage")
        quantity_precision = item.get("quantityPrecision")
        trade_min_quantity = item.get("tradeMinQuantity")

        max_lev_value = None
        try:
            max_lev_value = int(max_leverage) if max_leverage is not None else None
        except Exception:
            max_lev_value = None

        try:
            quantity_precision = int(quantity_precision) if quantity_precision is not None else None
        except Exception:
            quantity_precision = None

        try:
            trade_min_quantity = float(trade_min_quantity) if trade_min_quantity is not None else None
        except Exception:
            trade_min_quantity = None

        limits[symbol] = {
            "max_leverage": max_lev_value,
            "quantity_precision": quantity_precision,
            "trade_min_quantity": trade_min_quantity,
        }

    return limits


def normalize_leverage(symbol: str, leverage: Optional[int], symbol_limits: Dict[str, Dict[str, Any]]) -> int:
    if leverage is None:
        leverage = DEFAULT_LEVERAGE
    max_leverage = (symbol_limits.get(symbol) or {}).get("max_leverage") or DEFAULT_LEVERAGE
    return min(leverage, max_leverage)


def normalize_quantity(symbol: str, quantity: float, symbol_limits: Dict[str, Dict[str, Any]]) -> Optional[float]:
    if quantity is None:
        return None

    rules = symbol_limits.get(symbol) or {}
    precision = rules.get("quantity_precision")
    min_qty = rules.get("trade_min_quantity")

    try:
        qty = float(quantity)
    except Exception:
        return None

    if precision is not None and precision >= 0:
        factor = 10 ** precision
        qty = math.floor(qty * factor) / factor

    if min_qty is not None and qty < float(min_qty):
        qty = float(min_qty)

    if precision is not None and precision >= 0:
        qty = round(qty, precision)

    if qty <= 0:
        return None
    return qty


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


def _extract_ticker_price(ticker_payload: Any) -> Optional[float]:
    candidates = []
    if isinstance(ticker_payload, dict):
        for key in ("lastPrice", "price", "markPrice", "close", "last"):
            if key in ticker_payload:
                candidates.append(ticker_payload.get(key))
        data = ticker_payload.get("data")
        if isinstance(data, dict):
            for key in ("lastPrice", "price", "markPrice", "close", "last"):
                if key in data:
                    candidates.append(data.get(key))

    for value in candidates:
        price = _safe_float(value)
        if price > 0:
            return price
    return None


def _build_distinct_tp_prices(
    side: str,
    entry_price: float,
    raw_tp_prices: Dict[str, Any],
) -> Dict[str, Optional[float]]:
    min_gap = max(entry_price * (MIN_TP_GAP_PCT / 100.0), 1e-8)
    max_dist = entry_price * (MAX_TP_DISTANCE_PCT / 100.0)
    result: Dict[str, Optional[float]] = {"tp1": None, "tp2": None, "tp3": None, "tp4": None}

    prev = None
    for key in ("tp1", "tp2", "tp3", "tp4"):
        value = raw_tp_prices.get(key)
        if value is None:
            continue

        price = _safe_float(value)
        if price <= 0:
            continue

        if str(side).upper() in ("LONG", "BUY"):
            if price <= entry_price:
                price = entry_price + min_gap
            price = min(price, entry_price + max_dist)
            if prev is not None and price <= prev:
                price = prev + min_gap
            price = min(price, entry_price + max_dist)
            if prev is not None and price <= prev:
                continue
        else:
            if price >= entry_price:
                price = entry_price - min_gap
            price = max(price, entry_price - max_dist)
            if prev is not None and price >= prev:
                price = prev - min_gap
            price = max(price, entry_price - max_dist)
            if prev is not None and price >= prev:
                continue

        result[key] = round(price, 6)
        prev = result[key]

    return result


def _build_rr_tp_prices(side: str, entry_price: float, sl_price: float) -> Dict[str, Optional[float]]:
    if entry_price <= 0 or sl_price <= 0:
        return {"tp1": None, "tp2": None, "tp3": None, "tp4": None}

    risk = abs(entry_price - sl_price)
    if risk <= 0:
        return {"tp1": None, "tp2": None, "tp3": None, "tp4": None}

    side_upper = str(side).upper()
    if side_upper in ("LONG", "BUY"):
        raw = {
            "tp1": entry_price + risk * float(TP1_RR),
            "tp2": entry_price + risk * float(TP2_RR),
            "tp3": None,
            "tp4": None,
        }
    else:
        raw = {
            "tp1": entry_price - risk * float(TP1_RR),
            "tp2": entry_price - risk * float(TP2_RR),
            "tp3": None,
            "tp4": None,
        }

    return _build_distinct_tp_prices(side, entry_price, raw)


def _sanitize_sl_price(side: str, anchor_price: float, raw_sl: Optional[float], market_price: Optional[float]) -> Optional[float]:
    if anchor_price <= 0:
        return None

    min_dist = anchor_price * (MIN_SL_DISTANCE_PCT / 100.0)
    max_dist = anchor_price * (MAX_SL_DISTANCE_PCT / 100.0)
    side_upper = str(side).upper()

    sl = _safe_float(raw_sl)
    if sl <= 0:
        if side_upper in ("LONG", "BUY"):
            sl = anchor_price - min_dist
        else:
            sl = anchor_price + min_dist

    if side_upper in ("LONG", "BUY"):
        if sl >= anchor_price:
            sl = anchor_price - min_dist
        dist = abs(anchor_price - sl)
        dist = min(max(dist, min_dist), max_dist)
        sl = anchor_price - dist
        if market_price and sl >= market_price:
            sl = min(anchor_price - min_dist, market_price * 0.995)
    else:
        if sl <= anchor_price:
            sl = anchor_price + min_dist
        dist = abs(anchor_price - sl)
        dist = min(max(dist, min_dist), max_dist)
        sl = anchor_price + dist
        if market_price and sl <= market_price:
            sl = max(anchor_price + min_dist, market_price * 1.005)

    return round(sl, 6)


def symbol_in_sl_cooldown(symbol: str, trade_log: List[Dict[str, Any]], now: Optional[datetime] = None) -> bool:
    """True if `symbol`'s most recent CLOSE event in `trade_log` was an sl_hit
    within SYMBOL_SL_COOLDOWN_SECONDS. Shared by execute_open_action (real) and
    demo_engine.open_demo_trade - see the config constant's comment for why."""
    latest_sl_close: Optional[datetime] = None
    for entry in trade_log:
        if entry.get("event") != "close" or entry.get("symbol") != symbol or entry.get("reason") != "sl_hit":
            continue
        timestamp = entry.get("timestamp")
        if not timestamp:
            continue
        try:
            closed_at = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
        except ValueError:
            continue
        if latest_sl_close is None or closed_at > latest_sl_close:
            latest_sl_close = closed_at

    if latest_sl_close is None:
        return False
    now = now or datetime.now(UTC)
    return (now - latest_sl_close).total_seconds() < SYMBOL_SL_COOLDOWN_SECONDS


def _compute_be_stop_price(position_side: str, entry_price: float, market_price: Optional[float]) -> Optional[float]:
    if entry_price <= 0:
        return None

    be_stop_price = float(entry_price)
    if market_price:
        buffer_mult = BE_STOP_MARKET_BUFFER_PCT / 100.0
        if position_side == "LONG" and be_stop_price >= market_price:
            be_stop_price = round(market_price * (1.0 - buffer_mult), 6)
        elif position_side == "SHORT" and be_stop_price <= market_price:
            be_stop_price = round(market_price * (1.0 + buffer_mult), 6)

    return round(be_stop_price, 6)


def _compute_trailing_stop_price(
    position_side: str, extreme_price: float, atr: float, trail_multiplier: float = TRAIL_ATR_MULTIPLIER,
) -> Optional[float]:
    """ATR-distance trailing stop for the TP2 runner - trails behind the best price
    reached since breakeven, never ahead of it. Only the ratchet guard in
    manage_runner_exits decides whether to actually replace the live order with this.

    2026-08-28: trail_multiplier defaults to the flat TRAIL_ATR_MULTIPLIER (every
    existing caller that doesn't pass it is unaffected) but callers that know the
    trade's setup_family can pass TRAIL_ATR_MULTIPLIER * FAMILY_TRAIL_ATR_MULTIPLIER_
    FACTOR.get(family, 1.0) instead - see FAMILY_TIERED_EXITS_ENABLED in config.py."""
    if extreme_price <= 0 or atr <= 0:
        return None

    if position_side == "LONG":
        return round(extreme_price - trail_multiplier * atr, 6)
    return round(extreme_price + trail_multiplier * atr, 6)


def _is_more_favorable_stop(position_side: str, candidate: float, current: Optional[float], entry_price: float) -> bool:
    """True if candidate tightens the stop in the profitable direction by at least
    TRAIL_MIN_STOP_STEP_PCT of price - the ratchet guard that keeps the trail
    monotonic (never loosens) and filters ATR-noise-sized non-improvements."""
    if candidate is None:
        return False
    if current is None:
        return True

    min_step = abs(entry_price) * (TRAIL_MIN_STOP_STEP_PCT / 100.0)
    if position_side == "LONG":
        return candidate > current + min_step
    return candidate < current - min_step


def _is_sane_runner_price(
    reference_price: float, candidate_price: float, max_deviation_pct: Optional[float] = None,
) -> bool:
    """Circuit breaker against a bad exchange tick/candle feeding a runner decision -
    see RUNNER_EXIT_PRICE_SANITY_MAX_DEVIATION_PCT in config.py for the real incidents
    this guards against (klines glitches briefly reporting wildly wrong prices,
    journaled as fake profits since nothing validated them before use). Used both to
    check a price against the position's entry (the default, wider bound) and to
    cross-check the klines-based snapshot against a fresh ticker read (a tighter bound
    passed explicitly, see RUNNER_SNAPSHOT_TICKER_AGREEMENT_MAX_DEVIATION_PCT)."""
    if reference_price <= 0 or candidate_price <= 0:
        return False
    limit = RUNNER_EXIT_PRICE_SANITY_MAX_DEVIATION_PCT if max_deviation_pct is None else max_deviation_pct
    deviation_pct = abs(candidate_price - reference_price) / reference_price * 100.0
    return deviation_pct <= limit


def _runner_price_sanity_tolerance_pct(atr_percent: float, hours_held: float) -> float:
    """2026-08-08: how far a runner-leg price is allowed to have moved from entry
    before manage_runner_exits/_manage_demo_runner discard it as an implausible tick,
    scaled by the coin's own entry-time ATR% and how long the trade has actually had
    to move (sqrt-of-time, same "cumulative volatility" intuition as a random walk) -
    see RUNNER_EXIT_PRICE_SANITY_MIN_DEVIATION_PCT in config.py for the real incident
    (TUT-USDT) a flat cap missed. Floored at the original flat cap (protects calm/
    short-lived positions exactly as before) and ceilinged well below the BANK
    incident's ~900% single-tick glitch, so that's still caught.

    2026-08-08 follow-up: a trade opened before entry_snapshot existed has
    atr_percent=0 forever (can't be retrofitted) - the first version of this
    function floored those permanently regardless of hours_held, which is why the
    real TUT-USDT position (opened without an entry_snapshot) stayed stuck at the
     20% floor even 8+ hours in, never loosening as it kept being genuinely held
    longer. Missing ATR now falls back to a conservative assumed value so
    hours-held scaling still applies - a fresh position (hours_held small) still
    lands at/near the floor either way, so this doesn't weaken protection for the
    cases that actually matter (a bad tick minutes after open)."""
    if hours_held <= 0:
        return RUNNER_EXIT_PRICE_SANITY_MIN_DEVIATION_PCT
    effective_atr = atr_percent if atr_percent > 0 else RUNNER_EXIT_PRICE_SANITY_FALLBACK_ATR_PCT
    tolerance = effective_atr * RUNNER_EXIT_PRICE_SANITY_ATR_MULTIPLIER * (hours_held ** 0.5)
    return max(RUNNER_EXIT_PRICE_SANITY_MIN_DEVIATION_PCT, min(tolerance, RUNNER_EXIT_PRICE_SANITY_CEILING_PCT))


def _maybe_alert_implausible_runner_price(
    symbol: str,
    trade: Dict[str, Any],
    entry_price: float,
    candidate_price: float,
    tolerance_pct: float,
    update_trade_fn=None,
    is_demo: bool = False,
    book: Optional[str] = None,
) -> None:
    """2026-08-20: the circuit breaker above (_is_sane_runner_price) leaves a runner
    completely unmanaged for as long as its ticker stays outside tolerance, whether
    that's a real bad tick or a genuine large move (see IMPLAUSIBLE_RUNNER_PRICE_ALERT_
    INTERVAL_SECONDS in config.py - BOME-USDT case). The bot can't tell the two apart,
    so per the user's call: don't touch the breaker itself, just surface it - an
    hourly (throttled via meta, survives restarts) Telegram nudge per stuck position
    so the user can check the exchange and close manually if it's a real profit the
    bot won't act on. is_demo only changes the message tag, never the decision logic.

    2026-08-30: attaches a "Закрити позицію" button (see process_callback_updates'
    close_position handler) so the user doesn't have to ask Claude to close it by
    hand every time this fires - book ("real"/"demo"/"breakout_shadow") tells that
    handler which store to act on; defaults from is_demo when not given explicitly
    (callers that need to distinguish the shadow book from the regular demo book
    pass book= directly - see demo_engine.py's call site)."""
    persist = update_trade_fn or update_trade
    meta = trade.get("meta") or {}
    last_alert_at = _safe_float(meta.get("implausible_price_alert_at"))
    now = time.time()
    if last_alert_at and (now - last_alert_at) < IMPLAUSIBLE_RUNNER_PRICE_ALERT_INTERVAL_SECONDS:
        return

    resolved_book = book or ("demo" if is_demo else "real")
    dev_pct = (candidate_price - entry_price) / entry_price * 100.0 if entry_price else 0.0
    side = str(trade.get("side") or "").upper()
    tag = " (демо)" if is_demo else ""
    text = (
        f"⚠️{tag} {symbol} ({side}): раннер не керується автоматично - тікер "
        f"{candidate_price} відхилився від входу {entry_price} на {dev_pct:+.1f}% "
        f"(поріг {tolerance_pct:.1f}%). Це або реальний великий рух, або битий тік "
        f"біржі - бот не може відрізнити і тому не чіпає позицію. Перевір вручну і "
        f"закрий, якщо це прибуток."
    )
    try:
        if not send_message(text, reply_markup=make_close_position_button(symbol, resolved_book)):
            return
    except Exception as exc:
        print(f"Warning: failed to send implausible-runner-price alert for {symbol}: {exc}")
        return

    meta["implausible_price_alert_at"] = now
    try:
        persist(symbol, {"meta": meta})
    except Exception as exc:
        print(f"Warning: failed to persist implausible-price alert timestamp for {symbol}: {exc}")


def _migrate_shadow_close_to_demo(trade_id: str, close_entry: Dict[str, Any]) -> None:
    """Moves one breakout-shadow trade's full open/partial_close/close event chain
    into the general demo book, same rule this session has applied to every manual
    shadow close so far: a manual close always counts toward the tracked demo P&L,
    the same as the user closing it themselves on the real exchange would (see
    [[feedback_manual_close_counts_as_demo]]). Applies the migrated events' net
    effect to demo_state.json's virtual_balance too (not just the log) - a real bug
    caught earlier this session when that step was done by hand and skipped."""
    shadow_log = breakout_shadow_manager.load_trade_log()
    chain = [e for e in shadow_log if e.get("trade_id") == trade_id]
    if close_entry not in chain:
        chain.append(close_entry)

    demo_log = demo_trade_manager.load_trade_log()
    net_balance_effect = 0.0
    for ev in chain:
        migrated = dict(ev)
        migrated["id"] = str(migrated.get("id") or "") + "-migrated"
        migrated["source"] = "DEMO"
        migrated_meta = dict(migrated.get("meta") or {})
        migrated_meta["migrated_from"] = "BREAKOUT_SHADOW"
        migrated["meta"] = migrated_meta
        demo_log.append(migrated)
        if migrated.get("event") == "open":
            net_balance_effect -= _safe_float(migrated.get("entry_fee"))
        else:
            net_balance_effect += _safe_float(migrated.get("profit"))
    demo_trade_manager.save_trade_log(demo_log)
    demo_trade_manager.apply_profit_to_virtual_balance(net_balance_effect)
    demo_trade_manager.summarize_trade_log()


def _manual_close_from_telegram(executor: TradeExecutor, symbol: str, book: str) -> str:
    """Handles the "Закрити позицію" button on the implausible-runner-price alert
    (see _maybe_alert_implausible_runner_price / telegram_bot.make_close_position_
    button) - the same three actions this session has been doing by hand all day,
    now one tap instead of a Telegram message to Claude. Returns the toast text for
    answer_callback_query."""
    if book == "real":
        trade = get_active_trade(symbol)
        if not trade:
            return f"{symbol}: позиція вже закрита"
        side = str(trade.get("side") or "").upper()
        position_side = "LONG" if side in ("LONG", "BUY") else "SHORT"
        close_side = "SELL" if position_side == "LONG" else "BUY"
        positions_payload = executor.get_positions()
        current_qty = _current_position_quantity(positions_payload, symbol, position_side)
        if current_qty <= 0:
            return f"{symbol}: вже закрита на біржі"
        market_price = _extract_ticker_price(executor.client.get_ticker(symbol))
        if not market_price:
            raise RuntimeError("не вдалось отримати ціну з біржі")
        executor.place_market_partial_close(
            symbol=symbol, side=close_side, position_side=position_side, quantity=current_qty,
        )
        _cancel_open_stop_orders(executor, symbol, position_side)
        close_trade(
            symbol, exit_price=market_price, quantity=current_qty, reason="manual_close_by_user",
            close_meta={"sync": "telegram_button"},
        )
        entry_price = _safe_float(trade.get("entry_price"))
        pnl_pct = ((market_price - entry_price) / entry_price * 100.0) if position_side == "LONG" else ((entry_price - market_price) / entry_price * 100.0)
        return f"Закрито {symbol} по {market_price} ({pnl_pct:+.2f}%)"

    manager = breakout_shadow_manager if book == "breakout_shadow" else demo_trade_manager
    trade = manager.get_active_trade(symbol)
    if not trade:
        return f"{symbol}: позиція вже закрита"
    market_price = _extract_ticker_price(executor.client.get_ticker(symbol))
    if not market_price:
        raise RuntimeError("не вдалось отримати ціну з біржі")

    close_entry = manager.close_trade(symbol, market_price, reason="manual_close_by_user")
    if book == "breakout_shadow":
        _migrate_shadow_close_to_demo(close_entry["trade_id"], close_entry)
    else:
        demo_trade_manager.summarize_trade_log()

    profit = _safe_float(close_entry.get("profit"))
    return f"Закрито {symbol} по {market_price} (профіт ${profit:+.2f})"


def _momentum_lost(position_side: str, snapshot: Dict[str, Any]) -> Optional[str]:
    """Checks the four momentum-loss conditions for the runner leg - any ONE firing
    is enough to exit early rather than wait for the trailing stop. snapshot is a
    cached indicator reading (price/rsi/macd/macd_signal/ema20/volume_ratio), the
    same shape scanner.gather_coin_analysis produces."""
    macd_hist = _safe_float(snapshot.get("macd_hist"))
    if position_side == "LONG":
        if macd_hist <= 0:
            return "momentum_exit_macd"
    else:
        if macd_hist >= 0:
            return "momentum_exit_macd"

    rsi = _safe_float(snapshot.get("rsi"))
    if position_side == "LONG":
        if rsi < MOMENTUM_EXIT_RSI_LONG_THRESHOLD:
            return "momentum_exit_rsi"
    else:
        if rsi > MOMENTUM_EXIT_RSI_SHORT_THRESHOLD:
            return "momentum_exit_rsi"

    volume_ratio = _safe_float(snapshot.get("volume_ratio"))
    if volume_ratio < MOMENTUM_EXIT_MIN_VOLUME_RATIO:
        return "momentum_exit_volume"

    price = _safe_float(snapshot.get("price"))
    ema20 = _safe_float(snapshot.get("ema20"))
    if ema20 > 0:
        buffer = ema20 * (MOMENTUM_EXIT_EMA20_BUFFER_PCT / 100.0)
        if position_side == "LONG":
            if price < ema20 - buffer:
                return "momentum_exit_ema20"
        else:
            if price > ema20 + buffer:
                return "momentum_exit_ema20"

    return None


def _check_momentum_exit_confirmed(runner: Dict[str, Any], position_side: str, snapshot: Dict[str, Any]) -> Optional[str]:
    """Wraps _momentum_lost with a confirmation counter (2026-08-11 RR-asymmetry
    hot-fix - see MOMENTUM_EXIT_CONFIRM_STRIKES's config.py comment): a bare
    _momentum_lost() reason only actually triggers an exit once the SAME
    condition-class has persisted across MOMENTUM_EXIT_CONFIRM_STRIKES
    consecutive fresh snapshots. Mutates `runner["momentum_strikes"]`/
    `runner["momentum_strike_fetched_at"]` in place; caller is responsible for
    persisting `runner` either way (confirmed-exit or not)."""
    reason = _momentum_lost(position_side, snapshot)

    if not reason:
        if runner.get("momentum_strikes"):
            runner["momentum_strikes"] = 0
            runner["momentum_strike_fetched_at"] = None
        return None

    fetched_at = snapshot.get("_fetched_at")
    if fetched_at is not None and runner.get("momentum_strike_fetched_at") == fetched_at:
        # Same fetch we already counted a strike for on an earlier tick this
        # throttle window - not a new data point, don't double-count.
        pass
    else:
        runner["momentum_strikes"] = runner.get("momentum_strikes", 0) + 1
        runner["momentum_strike_fetched_at"] = fetched_at

    if runner["momentum_strikes"] >= MOMENTUM_EXIT_CONFIRM_STRIKES:
        return reason
    return None


def _refresh_runner_indicator_snapshot(
    client, symbol: str, trade: Dict[str, Any], update_trade_fn=None,
) -> Optional[Dict[str, Any]]:
    """Throttled klines-fetch + indicator recompute for one runner - same cost as
    scanning that symbol, so this is refreshed on RUNNER_INDICATOR_REFRESH_SECONDS,
    not every management tick. Fail-open: a fetch error returns the previous cached
    snapshot rather than blocking the trailing stop or forcing a momentum exit.

    update_trade_fn defaults to the real trade_manager.update_trade - demo_engine
    passes demo_trade_manager.update_trade instead so the cached snapshot persists
    to the correct store (this function's decision logic is otherwise identical for
    both real and demo runners)."""
    persist = update_trade_fn or update_trade
    meta = trade.get("meta") or {}
    runner = meta.get("runner") or {}
    momentum = runner.get("momentum") or {}
    last_check_at = _safe_float(momentum.get("last_check_at"))
    cached_snapshot = momentum.get("snapshot")

    now = time.time()
    if cached_snapshot and (now - last_check_at) < RUNNER_INDICATOR_REFRESH_SECONDS:
        return cached_snapshot

    try:
        _, analysis = scanner.gather_coin_analysis(symbol, exchange_client=client)
        if analysis is None:
            return cached_snapshot
    except Exception as exc:
        print(f"Warning: failed to refresh runner indicator snapshot for {symbol}: {exc}")
        return cached_snapshot

    snapshot = {
        "price": analysis.get("price"),
        "atr_raw": analysis.get("atr_raw"),
        "rsi": analysis.get("rsi"),
        "macd_hist": analysis.get("macd_hist"),
        "ema20": analysis.get("ema20"),
        "volume_ratio": analysis.get("volume_ratio"),
        "market_regime": analysis.get("market_regime"),
        # 2026-08-11: lets _check_momentum_exit_confirmed tell "a genuinely new
        # fetch" apart from "the same cached snapshot re-read on this tick" -
        # see MOMENTUM_EXIT_CONFIRM_STRIKES's config.py comment.
        "_fetched_at": now,
    }

    momentum = {"last_check_at": now, "snapshot": snapshot}
    runner["momentum"] = momentum
    meta["runner"] = runner
    persist(symbol, {"meta": meta})
    return snapshot


def _enforce_min_tp1_distance(side: str, entry_price: float, tp_prices: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
    if entry_price <= 0:
        return tp_prices

    min_dist = entry_price * (MIN_TP1_DISTANCE_PCT / 100.0)
    side_upper = str(side).upper()
    tp1 = _safe_float(tp_prices.get("tp1"))

    if side_upper in ("LONG", "BUY"):
        min_tp1 = entry_price + min_dist
        if tp1 <= 0 or tp1 < min_tp1:
            tp1 = min_tp1
    else:
        max_tp1 = entry_price - min_dist
        if tp1 <= 0 or tp1 > max_tp1:
            tp1 = max_tp1

    tp_prices = dict(tp_prices)
    tp_prices["tp1"] = round(tp1, 6)
    return _build_distinct_tp_prices(side, entry_price, tp_prices)


def build_tp_quantities(symbol: str, total_quantity: float, symbol_limits: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
    weights = [float(p) / 100.0 for p in TP_SPLIT_PCTS]
    if len(weights) != 4:
        weights = [0.5, 0.15, 0.15, 0.2]

    quantities: Dict[str, float] = {}
    allocated = 0.0
    tp_keys = ["tp1", "tp2", "tp3", "tp4"]

    for idx, key in enumerate(tp_keys):
        if idx < 3:
            part = normalize_quantity(symbol, total_quantity * weights[idx], symbol_limits)
            if part is None:
                part = 0.0
            remaining = max(total_quantity - allocated, 0.0)
            part = min(part, remaining)
        else:
            part = normalize_quantity(symbol, max(total_quantity - allocated, 0.0), symbol_limits)
            if part is None:
                part = 0.0

        quantities[key] = float(part)
        allocated += float(part)

    return quantities


def _extract_positions_list(payload: Any) -> Any:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        positions = payload.get("positions") or payload.get("data") or []
        if isinstance(positions, list):
            return positions
    return []


def _extract_open_orders_list(payload: Any) -> Any:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        orders = payload.get("orders") or payload.get("data") or payload.get("items") or []
        if isinstance(orders, list):
            return orders
    return []


def _current_position_quantity(positions: Any, symbol: str, position_side: str) -> float:
    side_upper = str(position_side or "").upper()
    for pos in _extract_positions_list(positions):
        if str(pos.get("symbol")) != symbol:
            continue
        pos_side = str(pos.get("positionSide") or pos.get("side") or "").upper()
        if pos_side and pos_side != side_upper:
            continue
        qty = abs(_safe_float(pos.get("positionAmt") or pos.get("availableAmt") or pos.get("size")))
        if qty > 0:
            return qty
    return 0.0


def _cancel_open_stop_orders(executor: TradeExecutor, symbol: str, position_side: str) -> int:
    try:
        orders_payload = executor.get_open_orders(symbol=symbol)
    except Exception as exc:
        print(f"Warning: failed to fetch open orders for {symbol}: {exc}")
        return 0

    canceled = 0
    for order in _extract_open_orders_list(orders_payload):
        order_type = str(order.get("type") or order.get("origType") or "").upper()
        order_side = str(order.get("positionSide") or "").upper()
        if order_type != "STOP_MARKET":
            continue
        if order_side and order_side != str(position_side).upper():
            continue

        order_id = order.get("orderId") or order.get("order_id")
        if not order_id:
            continue
        try:
            executor.cancel_order(symbol=symbol, order_id=str(order_id))
            canceled += 1
        except Exception as exc:
            print(f"Warning: failed to cancel old SL order {order_id} for {symbol}: {exc}")
    return canceled


def _replace_stop_order(
    executor: TradeExecutor,
    symbol: str,
    trade: Dict[str, Any],
    current_qty: float,
    position_side: str,
    close_side: str,
    new_stop_price: Optional[float],
    mode: str,
) -> bool:
    """Cancel whatever STOP_MARKET order currently protects this position and place a
    new one at new_stop_price - the shared cancel/replace mechanism used both by the
    one-time breakeven move (_move_trade_stop_to_breakeven, mode="AFTER_TP1") and by
    the ongoing ATR trailing-stop ratchet for the TP2 runner (mode="TRAILING_ATR")."""
    if current_qty <= 0 or new_stop_price is None:
        return False

    canceled = _cancel_open_stop_orders(executor, symbol, position_side)
    try:
        new_sl_order = executor.place_stop_market_close(
            symbol=symbol,
            side=close_side,
            position_side=position_side,
            stop_price=new_stop_price,
            quantity=current_qty,
            working_type="MARK_PRICE",
        )
        meta = trade.get("meta") or {}
        meta["be_moved"] = True
        meta["be_triggered_at_qty"] = round(current_qty, 8)
        meta["be_new_sl_price"] = new_stop_price
        meta["be_old_sl_canceled"] = canceled
        meta["be_new_sl_order"] = new_sl_order
        meta["be_move_mode"] = mode
        update_trade(symbol, {"stop_loss": new_stop_price, "meta": meta})
        print(f"Stop order replaced for {symbol}: new SL={new_stop_price}, mode={mode}")
        return True
    except Exception as exc:
        retried = False
        if isinstance(exc, BingXAPIError) and str(exc.code) == "110411":
            try:
                market_price = None
                try:
                    ticker_payload = executor.client.get_ticker(symbol)
                    market_price = _extract_ticker_price(ticker_payload)
                except Exception:
                    market_price = None

                if market_price:
                    buffer_mult = BE_STOP_MARKET_BUFFER_PCT / 100.0
                    retry_stop = round(
                        market_price * ((1.0 - buffer_mult) if position_side == "LONG" else (1.0 + buffer_mult)), 6
                    )
                    new_sl_order = executor.place_stop_market_close(
                        symbol=symbol,
                        side=close_side,
                        position_side=position_side,
                        stop_price=retry_stop,
                        quantity=current_qty,
                        working_type="MARK_PRICE",
                    )
                    meta = trade.get("meta") or {}
                    meta["be_moved"] = True
                    meta["be_triggered_at_qty"] = round(current_qty, 8)
                    meta["be_new_sl_price"] = retry_stop
                    meta["be_old_sl_canceled"] = canceled
                    meta["be_new_sl_order"] = new_sl_order
                    meta["be_move_mode"] = f"{mode}_FALLBACK"
                    update_trade(symbol, {"stop_loss": retry_stop, "meta": meta})
                    print(f"Stop order fallback-replaced for {symbol}: new SL={retry_stop}, mode={mode}")
                    retried = True
                    return True
            except Exception as retry_exc:
                print(f"Warning: failed to replace stop order for {symbol}: {retry_exc}")
                if isinstance(retry_exc, BingXAPIError) and isinstance(retry_exc.payload, dict):
                    req = retry_exc.payload.get("_request")
                    if req:
                        print(f"Stop replace request context: {req}")

        if not retried:
            print(f"Warning: failed to replace stop order for {symbol}: {exc}")
            if isinstance(exc, BingXAPIError) and isinstance(exc.payload, dict):
                req = exc.payload.get("_request")
                if req:
                    print(f"Stop replace request context: {req}")
        return False


def _move_trade_stop_to_breakeven(
    executor: TradeExecutor,
    symbol: str,
    trade: Dict[str, Any],
    current_qty: float,
    position_side: str,
    close_side: str,
    move_mode: str,
) -> bool:
    entry_price = _safe_float(trade.get("entry_price"))
    if entry_price <= 0:
        return False

    market_price = None
    try:
        ticker_payload = executor.client.get_ticker(symbol)
        market_price = _extract_ticker_price(ticker_payload)
    except Exception:
        market_price = None

    be_stop_price = _compute_be_stop_price(position_side, entry_price, market_price)
    if be_stop_price is None:
        return False

    return _replace_stop_order(
        executor, symbol, trade, current_qty, position_side, close_side, be_stop_price, mode=move_mode,
    )


def _format_stats_message(account_info: Optional[Dict[str, Any]] = None) -> str:
    stats = summarize_trade_log()
    active = list_active_trades() or {}
    active_count = len(active) if isinstance(active, dict) else 0

    tracking_since = stats.get("tracking_since") or "-"
    last_event_at = stats.get("last_event_at") or "-"
    total_closes = int(stats.get("total_closes") or 0)
    realized_events = int(stats.get("realized_events") or total_closes + int(stats.get("partial_closes") or 0))
    bot_realized_events = int(stats.get("bot_realized_events") or 0)

    lines = [
        "<b>Trading Stats</b>",
        f"Tracking since: <code>{tracking_since}</code>",
        f"Last event: <code>{last_event_at}</code>",
        f"Open now: <b>{active_count}</b>",
    ]

    # 2026-08-22: real trading has no virtual balance (unlike demo_state.json) -
    # it always sizes off the live exchange balance. What it lacked was demo's
    # equivalent of a fixed reference point to report ROI% against; real_trading_
    # state.json's starting_deposit (captured lazily on first scan cycle, see
    # _capture_real_starting_deposit) is that reference here.
    rts_state = real_trading_state.load_state()
    starting_deposit = _safe_float(rts_state.get("starting_deposit"))
    current_balance = _safe_float((account_info or {}).get("account_balance"))
    if starting_deposit > 0 and current_balance > 0:
        roi_pct = (current_balance - starting_deposit) / starting_deposit * 100.0
        lines.append(
            f"Balance: <b>{current_balance:.2f} USDT</b> (start {starting_deposit:.2f}) | ROI: <b>{roi_pct:+.2f}%</b>"
        )

    lines += [
        f"Signals: <b>{int(stats.get('total_signals') or 0)}</b>",
        f"Opens: <b>{int(stats.get('total_opens') or 0)}</b>",
        f"Closes: <b>{total_closes}</b>",
        f"Realized events: <b>{realized_events}</b>",
        f"Bot realized events: <b>{bot_realized_events}</b>",
        f"Skips: <b>{int(stats.get('total_skips') or 0)}</b>",
        f"Partial closes: <b>{int(stats.get('partial_closes') or 0)}</b>",
        f"Wins: <b>{int(stats.get('wins') or 0)}</b> | Losses: <b>{int(stats.get('losses') or 0)}</b> | BE: <b>{int(stats.get('breakeven') or 0)}</b>",
        f"Win rate (realized): <b>{float(stats.get('win_rate') or 0.0):.2f}%</b>",
        f"Win rate (bot realized): <b>{float(stats.get('bot_win_rate') or 0.0):.2f}%</b>",
        f"Win rate (full close): <b>{float(stats.get('close_win_rate') or 0.0):.2f}%</b>",
        f"Bot realized PnL (USDT): <b>{float(stats.get('bot_realized_profit_usdt') or 0.0):.6f}</b>",
        f"Bot avg realized PnL (USDT): <b>{float(stats.get('bot_average_profit_usdt') or 0.0):.6f}</b>",
        f"Bot profit factor: <b>{float(stats.get('bot_profit_factor') or 0.0):.4f}</b> | Expectancy: <b>{float(stats.get('bot_expectancy_usdt') or 0.0):.4f} USDT</b>",
        f"Bot average RR: <b>{float(stats.get('bot_average_rr') or 0.0):.4f}</b>",
        f"Bot max drawdown: <b>{float(stats.get('bot_max_drawdown_usdt') or 0.0):.4f} USDT</b>",
        f"Bot runner win rate: <b>{float(stats.get('bot_runner_win_rate') or 0.0):.2f}%</b> (positive-close: <b>{float(stats.get('bot_runner_positive_close_rate') or 0.0):.2f}%</b>)",
        f"Profit (USDT): <b>{float(stats.get('profit_usdt') or stats.get('profit') or 0.0):.6f}</b>",
        f"Partial profit (USDT): <b>{float(stats.get('partial_profit_usdt') or stats.get('partial_profit') or 0.0):.6f}</b>",
        f"Profit %: <b>{float(stats.get('profit_percent') or 0.0):.4f}%</b>",
        f"Avg profit (USDT, realized): <b>{float(stats.get('average_profit_usdt') or stats.get('average_profit') or 0.0):.6f}</b>",
        f"Avg profit (USDT, full close): <b>{float(stats.get('average_close_profit_usdt') or stats.get('average_close_profit') or 0.0):.6f}</b>",
        f"Avg profit %: <b>{float(stats.get('average_profit_percent') or 0.0):.4f}%</b>",
        f"Avg deal time: <b>{float(stats.get('average_duration_seconds') or 0.0):.1f}s</b>",
        f"Avg signal delay: <b>{float(stats.get('average_delay_seconds') or 0.0):.1f}s</b>",
        f"Fees paid: <b>{float(stats.get('total_fees_usdt') or 0.0):.4f} USDT</b> | Funding: <b>{float(stats.get('total_funding_usdt') or 0.0):.4f} USDT</b>",
    ]

    if total_closes > 0:
        lines.append(f"Total deal time: <b>{int(stats.get('total_duration_seconds') or 0)}s</b>")

    by_strategy = stats.get("by_strategy") if isinstance(stats.get("by_strategy"), dict) else {}
    for strategy_id, metrics in by_strategy.items():
        if not isinstance(metrics, dict):
            continue
        lines.append(
            f"- {strategy_id}: {int(metrics.get('closed_trades') or 0)} trades, "
            f"WR {float(metrics.get('trade_win_rate') or 0.0):.1f}%, "
            f"PF {float(metrics.get('profit_factor') or 0.0):.2f}"
        )

    return "\n".join(lines)


def _format_demo_stats_message() -> str:
    stats = demo_trade_manager.summarize_trade_log()
    active = demo_trade_manager.list_active_trades() or {}
    active_count = len(active) if isinstance(active, dict) else 0
    virtual_balance = demo_trade_manager.get_virtual_balance(DEMO_STARTING_BALANCE_USD)

    tracking_since = stats.get("tracking_since") or "-"
    last_event_at = stats.get("last_event_at") or "-"
    closed_trades = int(stats.get("closed_trades") or 0)
    excluded = int(stats.get("data_quality_issues_excluded") or 0)

    lines = [
        "<b>Demo Stats</b>",
        f"Tracking since: <code>{tracking_since}</code>",
        f"Last event: <code>{last_event_at}</code>",
        f"Open now: <b>{active_count}</b>",
        f"Virtual balance: <b>{virtual_balance:.2f} USDT</b> (start {DEMO_STARTING_BALANCE_USD:.0f})",
        f"Opens: <b>{int(stats.get('total_opens') or 0)}</b> | Closes: <b>{int(stats.get('total_closes') or 0)}</b> | Partial: <b>{int(stats.get('partial_closes') or 0)}</b>",
        f"Closed trades: <b>{closed_trades}</b> | Trade win rate: <b>{float(stats.get('trade_win_rate') or 0.0):.2f}%</b>",
        f"Profit factor: <b>{float(stats.get('profit_factor') or 0.0):.4f}</b> | Expectancy: <b>{float(stats.get('expectancy_usdt') or 0.0):.4f} USDT</b>",
        f"Average RR: <b>{float(stats.get('average_rr') or 0.0):.4f}</b>",
        f"Max drawdown: <b>{float(stats.get('max_drawdown_usdt') or 0.0):.4f} USDT</b> ({float(stats.get('max_drawdown_pct') or 0.0):.2f}%)",
        f"Profit (USDT): <b>{float(stats.get('profit_usdt') or stats.get('profit') or 0.0):.6f}</b>",
        f"Fees paid: <b>{float(stats.get('total_fees_usdt') or 0.0):.4f} USDT</b> | Funding: <b>{float(stats.get('total_funding_usdt') or 0.0):.4f} USDT</b>",
    ]

    if excluded:
        lines.append(f"⚠️ Excluded as bad data: <b>{excluded}</b>")

    by_strategy = stats.get("by_strategy") if isinstance(stats.get("by_strategy"), dict) else {}
    for strategy_id, metrics in by_strategy.items():
        if not isinstance(metrics, dict):
            continue
        lines.append(
            f"- {strategy_id}: {int(metrics.get('closed_trades') or 0)} trades, "
            f"WR {float(metrics.get('trade_win_rate') or 0.0):.1f}%, "
            f"PF {float(metrics.get('profit_factor') or 0.0):.2f}"
        )

    return "\n".join(lines)


def _is_entry_too_far_from_zone(coin: Dict[str, Any], market_price: Optional[float]) -> bool:
    drift_ratio = _entry_zone_drift_ratio(coin, market_price)
    return drift_ratio > MAX_ENTRY_OUT_OF_ZONE_PCT


def _entry_zone_drift_ratio(coin: Dict[str, Any], market_price: Optional[float]) -> float:
    if not market_price:
        return 0.0
    if _safe_float(coin.get("final_score")) >= HIGH_SCORE_ENTRY_ZONE_BYPASS:
        return 0.0
    entry_min = _safe_float(coin.get("entry_min"))
    entry_max = _safe_float(coin.get("entry_max"))
    if entry_min <= 0 or entry_max <= 0 or entry_max <= entry_min:
        return 0.0

    zone_size = max(entry_max - entry_min, 1e-12)
    if market_price < entry_min:
        drift = entry_min - market_price
    elif market_price > entry_max:
        drift = market_price - entry_max
    else:
        return 0.0

    return drift / zone_size


def _allow_entry_after_ai_recheck(
    coin: Dict[str, Any],
    market_price: Optional[float],
    drift_ratio: float,
) -> Dict[str, Any]:
    enabled = str(os.getenv("ENABLE_AI_ENTRY_ZONE_RECHECK", "true")).lower() in ("1", "true", "yes")
    if not enabled:
        return {"allow_entry": False, "score": None, "reason": "recheck disabled", "source": "ENTRY_RECHECK"}
    if market_price is None:
        return {"allow_entry": False, "score": None, "reason": "no live market price", "source": "ENTRY_RECHECK"}

    # drift_ratio is scaled to the (deliberately narrow, ~0.6*ATR wide) entry zone, not to price -
    # a completely normal few-percent price move can read as "300%+ drift" in that ratio, which
    # previously got sent to the AI verbatim and reliably misread as a catastrophic price move.
    # Compute the actual price-percentage move too, and lead with that instead.
    entry_ref = _safe_float(coin.get("entry"))
    if entry_ref <= 0:
        entry_min = _safe_float(coin.get("entry_min"))
        entry_max = _safe_float(coin.get("entry_max"))
        entry_ref = (entry_min + entry_max) / 2.0 if entry_min > 0 and entry_max > 0 else 0.0
    price_move_pct = (abs(float(market_price) - entry_ref) / entry_ref * 100.0) if entry_ref > 0 else 0.0

    review_coin = dict(coin)
    review_coin["current_market_price"] = round(float(market_price), 8)
    review_coin["price_move_from_entry_pct"] = round(price_move_pct, 2)
    review_coin["entry_recheck"] = True

    reason = str(review_coin.get("reason") or "")
    recheck_hint = (
        f"entry recheck: price has moved {price_move_pct:.2f}% from the planned entry "
        f"(market={float(market_price):.8f}, planned entry={entry_ref:.8f}) "
        f"while this signal was being processed"
    )
    review_coin["reason"] = f"{reason}; {recheck_hint}" if reason else recheck_hint

    final_score_result = {
        "score": coin.get("final_score"),
        "components": coin.get("score_components"),
    }
    ai_review = consult_final_score(review_coin, final_score_result)
    adjusted_score = _safe_float(coin.get("final_score")) + _safe_float(ai_review.get("delta"))
    required_score = max(MIN_AI_ENTRY_RECHECK_SCORE, 58.0 + min(float(drift_ratio) * 8.0, 10.0))
    allow_entry = (not ai_review.get("critical_veto")) and adjusted_score >= required_score

    return {
        "allow_entry": allow_entry,
        "score": round(adjusted_score, 2),
        "required_score": round(required_score, 2),
        "reason": str(ai_review.get("explanation") or ""),
        "source": f"{ai_review.get('provider', 'AI')}+ENTRY_RECHECK",
        "drift_pct": round(price_move_pct, 2),
    }


def _run_sl_postmortem(client, symbol: str, trade: Dict[str, Any]) -> None:
    """Real-trade-only AI post-mortem for a stop-loss hit (see
    reconcile_trade_journal's sl_hit detection above) - which entry indicator most
    likely failed, using indicators-at-entry plus a fresh re-scan at SL time. Result
    is recorded into the coin's "passport" (coin_memory.append_sl_postmortem) for
    future reference. Best-effort: never raises, never blocks/risks the trade close
    that already happened before this is called."""
    if not _ai_provider_ready():
        return

    meta = trade.get("meta") or {}
    signal_reason = str(meta.get("signal_reason") or "")
    entry_indicators = [token.strip() for token in signal_reason.split(",") if token.strip() in KNOWN_INDICATORS]
    if not entry_indicators:
        return  # nothing to attribute blame to - not worth an AI call

    try:
        _, analysis = scanner.gather_coin_analysis(symbol, exchange_client=client)
    except Exception as exc:
        print(f"Warning: SL post-mortem re-scan failed for {symbol}: {exc}")
        analysis = None
    if not analysis:
        return

    side = str(trade.get("side") or "").upper()
    entry_price = _safe_float(trade.get("entry_price"))
    stop_loss = _safe_float(trade.get("stop_loss"))
    opened_at = trade.get("opened_at")
    duration_seconds = None
    if opened_at:
        try:
            duration_seconds = (datetime.now(UTC) - datetime.fromisoformat(str(opened_at).replace("Z", "+00:00"))).total_seconds()
        except Exception:
            duration_seconds = None

    context = {
        "symbol": symbol,
        "side": side,
        "entry_price": entry_price,
        "stop_loss": stop_loss,
        "duration_seconds": duration_seconds,
        "entry_indicators": entry_indicators,
        "strategy": meta.get("strategy"),
        "market_regime": meta.get("market_regime"),
        "fresh_snapshot": {
            "price": analysis.get("price"),
            "rsi": analysis.get("rsi"),
            "macd": analysis.get("macd"),
            "macd_signal": analysis.get("macd_signal"),
            "macd_hist": analysis.get("macd_hist"),
            "ema20": analysis.get("ema20"),
            "ema50": analysis.get("ema50"),
            "ema200": analysis.get("ema200"),
            "volume_ratio": analysis.get("volume_ratio"),
            "atr_percent": analysis.get("atr_percent"),
        },
    }

    result = analyze_stop_loss(context)
    if not result.get("applied"):
        print(f"SL post-mortem not applied for {symbol}: {result.get('reason')}")
        return

    append_sl_postmortem(symbol, {
        "ts": datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "trade_id": trade.get("trade_id"),
        "side": side,
        "entry_price": entry_price,
        "stop_loss": stop_loss,
        "entry_indicators": entry_indicators,
        "blamed_indicator": result.get("blamed_indicator"),
        "explanation": result.get("explanation"),
        "confidence": result.get("confidence"),
    })
    print(f"SL post-mortem for {symbol}: blamed={result.get('blamed_indicator')} - {result.get('explanation')}")


def reconcile_trade_journal(executor: TradeExecutor, positions_payload: Any = None) -> None:
    active = list_active_trades() or {}
    if not isinstance(active, dict) or not active:
        return

    # 2026-08-22: positions_payload can be pre-fetched once by the caller (see
    # _manage_active_trades) and shared across reconcile/partial-TP/auto-BE -
    # these 3 functions used to each independently call get_positions() on
    # every ~2s scan-progress tick, tripling calls to that endpoint for
    # identical data. Found live: BingX started returning error 100410
    # ("endpoint trigger frequency limit... disabled period") on this account,
    # which plausibly explains the perceived per-symbol scan slowdown - a
    # rate-limited/retried call on the same thread that prints scan progress
    # stalls the whole progress line. Standalone calls (tests, other callers)
    # keep working unchanged by fetching internally when None is passed.
    if positions_payload is None:
        try:
            positions_payload = executor.get_positions()
        except Exception as exc:
            print(f"Warning: failed to fetch positions for trade reconciliation: {exc}")
            return

    for symbol, trade in active.items():
        if not isinstance(trade, dict):
            continue
        if (trade.get("meta") or {}).get("source") != "BOT_RECOMMENDED":
            # Externally-placed trades never get an auto-close/PnL logged here -
            # we don't know their real fill price, and fabricating stats for a
            # trade the bot didn't manage would corrupt bot-attributed metrics.
            # But a stale entry that's already closed live still poisons
            # _maybe_dispatch_real's "already open" dedup check forever, silently
            # blocking autonomous real trading on that symbol - see the 61-entry/
            # 58-stale journal found live on 2026-08-22. Drop only the dead
            # journal entry itself once confirmed closed on the exchange; no
            # close event is logged, so it never touches trade_stats.json.
            side = str(trade.get("side") or "").upper()
            position_side = "LONG" if side in ("LONG", "BUY") else "SHORT"
            current_qty = _current_position_quantity(positions_payload, symbol, position_side)
            # 2026-08-26: same confirm-before-acting fix as the BOT_RECOMMENDED
            # branch below - a single flaky zero reading here used to drop the
            # journal entry outright, which would then make _maybe_dispatch_real's
            # "already open" dedup check blind to a still-genuinely-open external
            # position, risking a second real order stacked on top of it.
            ext_meta = trade.get("meta") or {}
            ext_zero_pending_since = ext_meta.get("reconcile_zero_confirm_at")
            if current_qty <= 0.0:
                if not ext_zero_pending_since:
                    try:
                        confirm_ts = datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
                        update_trade(symbol, {"meta": {**ext_meta, "reconcile_zero_confirm_at": confirm_ts}})
                        print(f"Reconcile: {symbol} (external) reads zero position - awaiting a second confirming pass before dropping it")
                    except Exception as exc:
                        print(f"Warning: failed to record reconcile zero-confirm for external {symbol}: {exc}")
                    continue
                try:
                    remove_trade(symbol)
                    print(f"Reconcile: dropped stale external journal entry for {symbol} (no longer open on exchange)")
                except Exception as exc:
                    print(f"Warning: failed to drop stale external entry for {symbol}: {exc}")
            elif ext_zero_pending_since:
                try:
                    update_trade(symbol, {"meta": {**ext_meta, "reconcile_zero_confirm_at": None}})
                except Exception as exc:
                    print(f"Warning: failed to clear reconcile zero-confirm for external {symbol}: {exc}")
            continue

        prev_qty = abs(_safe_float(trade.get("quantity")))
        if prev_qty <= 0:
            continue

        side = str(trade.get("side") or "").upper()
        position_side = "LONG" if side in ("LONG", "BUY") else "SHORT"
        current_qty = _current_position_quantity(positions_payload, symbol, position_side)

        # 2026-08-26: found live - a single get_positions() snapshot reading
        # empty/incomplete (BingX periodically returns this under load; this
        # exact account hit repeated 100410 rate-limit errors today) was
        # enough to permanently log a genuinely still-open position as
        # closed - 9 real positions got fake-closed in one reconcile pass and
        # were rediscovered minutes later as untracked "external" opens,
        # losing their entry/SL bookkeeping and dropping out of active
        # management (trailing/BE/TP1) even though their real exchange-side
        # SL/TP orders kept holding fine. A zero reading now must persist
        # across two separate reconcile passes before ever being acted on -
        # the first zero just gets remembered on the trade's own meta (this
        # is already a bot-managed trade being loaded/saved right here) and
        # re-checked next pass; a later non-zero reading clears it.
        meta = trade.get("meta") or {}
        zero_pending_since = meta.get("reconcile_zero_confirm_at")
        if current_qty <= 0.0 and not zero_pending_since:
            try:
                confirm_ts = datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
                update_trade(symbol, {"meta": {**meta, "reconcile_zero_confirm_at": confirm_ts}})
                print(f"Reconcile: {symbol} reads zero position - awaiting a second confirming pass before logging a close")
            except Exception as exc:
                print(f"Warning: failed to record reconcile zero-confirm for {symbol}: {exc}")
            continue
        if current_qty > 0.0 and zero_pending_since:
            try:
                update_trade(symbol, {"meta": {**meta, "reconcile_zero_confirm_at": None}})
            except Exception as exc:
                print(f"Warning: failed to clear reconcile zero-confirm for {symbol}: {exc}")

        market_price = None
        try:
            ticker_payload = executor.client.get_ticker(symbol)
            market_price = _extract_ticker_price(ticker_payload)
        except Exception:
            market_price = None
        exit_price = float(market_price or _safe_float(trade.get("entry_price")))

        # Position fully closed on exchange: record real close with possibly negative PnL.
        if current_qty <= 0.0:
            # No fill-price webhook exists - approximate whether this was the SL order
            # filling by checking if the current ticker still sits on the losing side of
            # the stored stop_loss (same side-aware comparison demo_engine.py uses for its
            # own SL detection). A sharp reversal between the fill and this poll can cause
            # a false negative (falls back to the generic reason) but never a false
            # positive, which is the safer failure mode for the AI post-mortem trigger below.
            stop_loss = _safe_float(trade.get("stop_loss"))
            sl_hit = False
            if stop_loss > 0 and market_price:
                sl_hit = (market_price <= stop_loss) if position_side == "LONG" else (market_price >= stop_loss)
            reason = "sl_hit" if sl_hit else "exchange_position_closed"

            try:
                close_trade(
                    symbol=symbol,
                    exit_price=exit_price,
                    quantity=prev_qty,
                    reason=reason,
                    close_meta={"sync": "reconcile", "market_price": market_price},
                )
                print(f"Reconcile close logged for {symbol}: qty={prev_qty}, exit={exit_price}, reason={reason}")
            except Exception as exc:
                print(f"Warning: failed to reconcile close for {symbol}: {exc}")
                continue

            if sl_hit:
                try:
                    _run_sl_postmortem(executor.client, symbol, trade)
                except Exception as exc:
                    print(f"Warning: SL post-mortem failed for {symbol}: {exc}")
            continue

        # Position reduced: log partial close profit/loss. Under the current TP
        # structure (TP_SPLIT_PCTS=(75,25,0,0)) TP1 is the only level that ever
        # gets a real exchange trigger order - TP2-4 are informational only,
        # never placed (see manage_partial_take_profits's dead tp2/tp3/tp4
        # fallback loop) - so any qty reduction reconcile detects for a
        # BOT_RECOMMENDED trade is always the TP1 fill. 2026-08-21: tagged
        # "tp1_hit" (was the generic "exchange_partial_close") to match
        # demo_engine's naming - trade_manager.py's per-leg stats
        # (_metrics_for_trade_group) key off this exact reason string to
        # separate the TP1 leg from the runner leg, same as demo already does.
        if current_qty < (prev_qty - max(prev_qty * 0.005, 1e-9)):
            partial_qty = prev_qty - current_qty
            try:
                log_partial_close(
                    symbol=symbol,
                    exit_price=exit_price,
                    quantity=partial_qty,
                    reason="tp1_hit",
                    close_meta={"sync": "reconcile", "market_price": market_price},
                )
                print(f"Reconcile partial logged for {symbol}: qty={partial_qty}, exit={exit_price}")
            except Exception as exc:
                print(f"Warning: failed to reconcile partial close for {symbol}: {exc}")
            continue

        # If position was increased externally, sync local quantity to prevent future accounting drift.
        if current_qty > (prev_qty + max(prev_qty * 0.01, 1e-9)):
            try:
                update_trade(symbol, {"quantity": current_qty})
            except Exception as exc:
                print(f"Warning: failed to sync increased qty for {symbol}: {exc}")


def manage_auto_breakeven(executor: TradeExecutor, positions_payload: Any = None) -> None:
    active = list_active_trades() or {}
    if not isinstance(active, dict) or not active:
        return

    if positions_payload is None:
        try:
            positions_payload = executor.get_positions()
        except Exception as exc:
            print(f"Warning: failed to fetch positions for auto-BE: {exc}")
            return

    for symbol, trade in active.items():
        if not isinstance(trade, dict):
            continue
        if (trade.get("meta") or {}).get("source") != "BOT_RECOMMENDED":
            continue

        be_state = bool((trade.get("meta") or {}).get("be_moved"))
        if be_state:
            continue

        entry_price = _safe_float(trade.get("entry_price"))
        stop_loss = _safe_float(trade.get("stop_loss"))
        initial_qty = abs(_safe_float(trade.get("quantity")))
        if entry_price <= 0 or stop_loss <= 0 or initial_qty <= 0:
            continue

        side = str(trade.get("side") or "").upper()
        position_side = "LONG" if side in ("LONG", "BUY") else "SHORT"
        close_side = "SELL" if position_side == "LONG" else "BUY"

        current_qty = _current_position_quantity(positions_payload, symbol, position_side)
        if current_qty <= 0:
            continue

        tp1_hit = False

        # Primary trigger: TP1 exchange order is no longer in open orders.
        tp1_order_id = None
        tp_meta = (trade.get("meta") or {}).get("tp_orders") or {}
        tp1_meta = tp_meta.get("tp1") if isinstance(tp_meta, dict) else None
        if isinstance(tp1_meta, dict):
            order_obj = tp1_meta.get("order")
            if isinstance(order_obj, dict):
                order_data = order_obj.get("order") if isinstance(order_obj.get("order"), dict) else order_obj
                tp1_order_id = order_data.get("orderId") or order_data.get("orderID") or order_data.get("order_id")

        if tp1_order_id:
            try:
                open_orders_payload = executor.get_open_orders(symbol=symbol)
                open_ids = set()
                for order in _extract_open_orders_list(open_orders_payload):
                    oid = order.get("orderId") or order.get("orderID") or order.get("order_id")
                    if oid is not None:
                        open_ids.add(str(oid))
                if str(tp1_order_id) not in open_ids:
                    tp1_hit = True
            except Exception:
                tp1_hit = False

        # Fallback trigger: position reduced roughly by TP1 share.
        if not tp1_hit:
            tp1_target_left = initial_qty * (1.0 - (float(TP_SPLIT_PCTS[0]) / 100.0))
            if current_qty <= tp1_target_left + (initial_qty * 0.02):
                tp1_hit = True

        if not tp1_hit:
            continue

        _move_trade_stop_to_breakeven(
            executor,
            symbol,
            trade,
            current_qty,
            position_side,
            close_side,
            move_mode="AFTER_TP1",
        )


def manage_partial_take_profits(executor: TradeExecutor, positions_payload: Any = None) -> None:
    active = list_active_trades() or {}
    if not isinstance(active, dict) or not active:
        return

    if positions_payload is None:
        try:
            positions_payload = executor.get_positions()
        except Exception as exc:
            print(f"Warning: failed to fetch positions for partial TP: {exc}")
            return

    for symbol, trade in active.items():
        if not isinstance(trade, dict):
            continue
        meta = trade.get("meta") or {}
        plan = meta.get("partial_tp_plan") or {}
        if not isinstance(plan, dict) or not plan:
            continue

        side = str(trade.get("side") or "").upper()
        position_side = "LONG" if side in ("LONG", "BUY") else "SHORT"
        close_side = "SELL" if position_side == "LONG" else "BUY"

        current_qty = _current_position_quantity(positions_payload, symbol, position_side)
        if current_qty <= 0:
            continue

        changed = False
        try:
            ticker_payload = executor.client.get_ticker(symbol)
            market_price = _extract_ticker_price(ticker_payload)
        except Exception:
            market_price = None
        if not market_price:
            continue

        for tp_key in ("tp2", "tp3", "tp4"):
            item = plan.get(tp_key)
            if not isinstance(item, dict):
                continue
            if item.get("executed"):
                continue

            tp_price = _safe_float(item.get("price"))
            planned_qty = _safe_float(item.get("quantity"))
            if tp_price <= 0 or planned_qty <= 0:
                continue

            triggered = (market_price >= tp_price) if position_side == "LONG" else (market_price <= tp_price)
            if not triggered:
                continue

            close_qty = min(planned_qty, current_qty)
            close_qty = normalize_quantity(symbol, close_qty, {}) or close_qty
            if close_qty <= 0:
                continue

            try:
                resp = executor.place_market_partial_close(
                    symbol=symbol,
                    side=close_side,
                    position_side=position_side,
                    quantity=close_qty,
                )
                item["executed"] = True
                item["executed_qty"] = close_qty
                item["executed_price_trigger"] = market_price
                item["executed_response"] = resp
                current_qty = max(current_qty - close_qty, 0.0)
                changed = True
                print(f"{tp_key.upper()} partial close executed for {symbol}: qty={close_qty}, trigger={market_price}")
            except Exception as exc:
                print(f"Warning: failed partial close {tp_key.upper()} for {symbol}: {exc}")
                if isinstance(exc, BingXAPIError) and isinstance(exc.payload, dict):
                    req = exc.payload.get("_request")
                    if req:
                        print(f"{tp_key.upper()} partial close request context: {req}")

        if changed:
            meta["partial_tp_plan"] = plan
            update_trade(symbol, {"meta": meta})


def _manage_active_trades(executor: TradeExecutor) -> None:
    """Runs reconcile_trade_journal/manage_partial_take_profits/manage_auto_
    breakeven as one shared-fetch triplet. 2026-08-22: these 3 always ran
    back-to-back at every call site, but each independently called
    executor.get_positions() - 3x the requests to the same endpoint for
    identical data, every ~2s during a scan (see on_scan_progress). Found
    live: BingX started rate-limiting that endpoint (error 100410) on this
    account. One shared fetch, reused by all 3, cuts that specific call
    volume by 3x."""
    try:
        positions_payload = executor.get_positions()
    except Exception as exc:
        print(f"Warning: failed to fetch positions for active-trade management: {exc}")
        positions_payload = None

    reconcile_trade_journal(executor, positions_payload)
    manage_partial_take_profits(executor, positions_payload)
    manage_auto_breakeven(executor, positions_payload)


def manage_runner_exits(executor: TradeExecutor) -> None:
    """Manages the TP2 "runner" leg (25% of the position) once TP1 has filled and SL
    is at breakeven: an ATR trailing stop that only ever ratchets in the profitable
    direction, plus a momentum-loss early exit that force-closes the runner the moment
    any one of {MACD reversal, RSI drop-through, volume collapse, EMA20 break} fires.
    Deliberately NOT called from on_scan_progress - the momentum check does a full
    klines fetch per symbol, the same cost class demo_engine.check_demo_positions was
    already excluded from that path to avoid a scan-speed regression."""
    active = list_active_trades() or {}
    if not isinstance(active, dict) or not active:
        return

    try:
        positions_payload = executor.get_positions()
    except Exception as exc:
        print(f"Warning: failed to fetch positions for runner management: {exc}")
        return

    for symbol, trade in active.items():
        if not isinstance(trade, dict):
            continue
        if (trade.get("meta") or {}).get("source") != "BOT_RECOMMENDED":
            continue

        meta = trade.get("meta") or {}
        if not meta.get("be_moved"):
            continue  # runner phase only starts once TP1 has filled and SL moved to breakeven

        side = str(trade.get("side") or "").upper()
        position_side = "LONG" if side in ("LONG", "BUY") else "SHORT"
        close_side = "SELL" if position_side == "LONG" else "BUY"
        entry_price = _safe_float(trade.get("entry_price"))

        runner = meta.get("runner") or {}
        trailing = runner.get("trailing") or {"active": False, "extreme_price": None, "stop_price": None, "last_update_at": 0.0}

        entry_snapshot = meta.get("entry_snapshot") or {}
        atr_percent_at_entry = _safe_float(entry_snapshot.get("atr_percent"))
        try:
            opened_dt = datetime.fromisoformat(str(trade.get("opened_at")).replace("Z", "+00:00"))
            hours_held = (datetime.now(UTC) - opened_dt).total_seconds() / 3600.0
        except Exception:
            hours_held = 0.0
        runner_price_tolerance_pct = _runner_price_sanity_tolerance_pct(atr_percent_at_entry, hours_held)

        current_qty = _current_position_quantity(positions_payload, symbol, position_side)
        if current_qty <= 0:
            # Trailing stop order already filled on the exchange since our last tick.
            exit_price = _safe_float(trailing.get("stop_price")) or _safe_float(trade.get("stop_loss"))
            try:
                close_trade(symbol, exit_price=exit_price, reason="trailing_stop_hit", close_meta={"sync": "runner_exit"})
                print(f"Runner trailing stop filled for {symbol} at {exit_price}")
            except Exception as exc:
                print(f"Warning: failed to close {symbol} after trailing stop fill: {exc}")
            continue

        # Ticker fetched first and validated against entry - the single source of truth
        # for this tick's ratchet, and a cross-check for the (separately fetched, klines-
        # based) momentum snapshot below: two independent BingX endpoints disagreeing is
        # a much stronger tell of a bad tick/candle than either one looking odd alone.
        try:
            ticker_payload = executor.client.get_ticker(symbol)
            market_price = _extract_ticker_price(ticker_payload)
        except Exception:
            market_price = None
        if not market_price or not _is_sane_runner_price(entry_price, market_price, runner_price_tolerance_pct):
            if market_price:
                print(
                    f"Warning: discarding implausible runner ticker price for {symbol} "
                    f"({market_price} vs entry {entry_price}, tolerance {runner_price_tolerance_pct:.1f}%) - likely a bad exchange tick"
                )
                _maybe_alert_implausible_runner_price(
                    symbol, trade, entry_price, market_price, runner_price_tolerance_pct,
                )
            continue

        snapshot = _refresh_runner_indicator_snapshot(executor.client, symbol, trade)
        if snapshot and not _is_sane_runner_price(entry_price, _safe_float(snapshot.get("price")), runner_price_tolerance_pct):
            print(
                f"Warning: discarding implausible runner snapshot price for {symbol} "
                f"({snapshot.get('price')} vs entry {entry_price}) - likely a bad exchange tick/candle"
            )
            snapshot = None
        if snapshot and not _is_sane_runner_price(
            market_price, _safe_float(snapshot.get("price")), RUNNER_SNAPSHOT_TICKER_AGREEMENT_MAX_DEVIATION_PCT,
        ):
            print(
                f"Warning: discarding runner snapshot for {symbol} - klines price "
                f"{snapshot.get('price')} disagrees with live ticker {market_price}"
            )
            snapshot = None
        if snapshot:
            momentum_reason = _check_momentum_exit_confirmed(runner, position_side, snapshot)
            if momentum_reason:
                try:
                    executor.place_market_partial_close(
                        symbol=symbol, side=close_side, position_side=position_side, quantity=current_qty,
                    )
                    _cancel_open_stop_orders(executor, symbol, position_side)
                    close_trade(
                        symbol, exit_price=_safe_float(snapshot.get("price")), quantity=current_qty,
                        reason=momentum_reason, close_meta={"sync": "runner_exit", "snapshot": snapshot},
                    )
                    print(f"Runner momentum exit for {symbol}: {momentum_reason}")
                except Exception as exc:
                    print(f"Warning: failed to close {symbol} on momentum exit ({momentum_reason}): {exc}")
                continue
            # Not confirmed yet (or momentum re-cleared) - runner's strike counter
            # was mutated above; falls through to persist it via the meta["runner"]
            # = runner / update_trade(...) at the bottom of this loop iteration,
            # same as before.

        extreme_price = _safe_float(trailing.get("extreme_price")) or market_price
        extreme_price = max(extreme_price, market_price) if position_side == "LONG" else min(extreme_price, market_price)
        trailing["extreme_price"] = extreme_price

        atr = _safe_float((snapshot or {}).get("atr_raw"))
        if atr > 0:
            # 2026-08-28 family-tiered exits: widen/tighten the trail per the setup
            # family tagged at open - see FAMILY_TIERED_EXITS_ENABLED in config.py.
            # Unlisted/None family (untagged legacy trades, or the gate disabled at
            # open time) falls back to factor 1.0 - today's flat TRAIL_ATR_MULTIPLIER.
            family_factor = 1.0
            if FAMILY_TIERED_EXITS_ENABLED:
                family_factor = FAMILY_TRAIL_ATR_MULTIPLIER_FACTOR.get(entry_snapshot.get("setup_family"), 1.0)
            candidate = _compute_trailing_stop_price(
                position_side, extreme_price, atr, trail_multiplier=TRAIL_ATR_MULTIPLIER * family_factor,
            )
            current_stop = _safe_float(trade.get("stop_loss")) or None
            now = time.time()
            last_update_at = _safe_float(trailing.get("last_update_at"))

            if (
                _is_more_favorable_stop(position_side, candidate, current_stop, entry_price)
                and (now - last_update_at) >= TRAIL_UPDATE_MIN_INTERVAL_SECONDS
            ):
                if _replace_stop_order(
                    executor, symbol, trade, current_qty, position_side, close_side, candidate, mode="TRAILING_ATR",
                ):
                    trailing["active"] = True
                    trailing["stop_price"] = candidate
                    trailing["last_update_at"] = now

        runner["trailing"] = trailing
        meta["runner"] = runner
        update_trade(symbol, {"meta": meta})


def _evaluate_funding_timing(
    position_side: str,
    last_funding_rate: float,
    next_funding_time_ms: float,
    held_hours: float,
    now_ms: float,
) -> Optional[str]:
    """Pure decision function for FUNDING_AWARE_TIMEOUT_ENABLED (see config.py's
    comment for the full rationale and the correction vs. a naive "8h since open"
    assumption). Returns a close reason, or None to keep holding.

    signed_rate is the funding rate from THIS position's own point of view -
    positive means we'd RECEIVE it, negative means we'd PAY it (BingX uses the
    standard perp convention: a positive raw rate means longs pay shorts, so a
    LONG's signed rate is the negation of the raw rate; a SHORT's is the raw
    rate unchanged)."""
    if held_hours < FUNDING_AWARE_TIMEOUT_HOURS - (FUNDING_AWARE_CHECK_LEAD_MINUTES / 60.0):
        return None

    side = "LONG" if str(position_side).upper() in ("LONG", "BUY") else "SHORT"
    raw_rate = float(last_funding_rate or 0.0)
    signed_rate = -raw_rate if side == "LONG" else raw_rate

    if abs(signed_rate) < FUNDING_AWARE_NEGLIGIBLE_RATE:
        return "funding_neutral_timeout" if held_hours >= FUNDING_AWARE_TIMEOUT_HOURS else None

    minutes_to_funding = (float(next_funding_time_ms) - float(now_ms)) / 60000.0

    if signed_rate < 0:
        # Unfavorable - don't wait around hoping it improves, get out now rather
        # than risk missing the dodge window on the next (throttled) check.
        return "funding_dodge"

    # Favorable from here on - want to actually collect it, not just avoid it.
    if 0.0 < minutes_to_funding <= FUNDING_AWARE_CLOSE_BUFFER_MINUTES:
        return None  # about to receive it - hold a moment longer
    if -FUNDING_AWARE_CLOSE_BUFFER_MINUTES <= minutes_to_funding <= 0.0:
        return "funding_collected"  # just crossed - collected it
    if held_hours >= FUNDING_AWARE_TIMEOUT_HOURS:
        return "funding_favorable_timeout"  # not near a crossing either way - close on schedule
    return None


def _refresh_funding_snapshot(client, symbol: str, trade: Dict[str, Any], update_trade_fn=None) -> Optional[Dict[str, Any]]:
    """Throttled bingx.get_premium_index fetch + cache, same pattern as
    _refresh_runner_indicator_snapshot - position management ticks far more often
    (PARTIAL_TP_CHECK_SECONDS) than this needs to actually hit the API. Fail-open:
    a fetch error returns the previous cached snapshot."""
    persist = update_trade_fn or update_trade
    meta = trade.get("meta") or {}
    funding_check = meta.get("funding_check") or {}
    last_check_at = _safe_float(funding_check.get("last_check_at"))
    cached_snapshot = funding_check.get("snapshot")

    now = time.time()
    if cached_snapshot and (now - last_check_at) < FUNDING_CHECK_REFRESH_SECONDS:
        return cached_snapshot

    try:
        data = client.get_premium_index(symbol)
        next_funding_time = _safe_float((data or {}).get("nextFundingTime"))
        if not data or not next_funding_time:
            return cached_snapshot
    except Exception as exc:
        print(f"Warning: failed to fetch funding info for {symbol}: {exc}")
        return cached_snapshot

    snapshot = {
        "last_funding_rate": _safe_float(data.get("lastFundingRate")),
        "next_funding_time": next_funding_time,
        "_fetched_at": now,
    }
    meta["funding_check"] = {"last_check_at": now, "snapshot": snapshot}
    try:
        persist(symbol, {"meta": meta})
    except Exception as exc:
        print(f"Warning: failed to persist funding snapshot for {symbol}: {exc}")
    return snapshot


def manage_funding_aware_timeout(executor: TradeExecutor) -> None:
    """2026-08-30: see FUNDING_AWARE_TIMEOUT_ENABLED's config.py comment. Runs
    ahead of manage_stale_pretp1_positions (same pre-TP1 population, lower default
    threshold at 8h vs 24h) - that function's regime-based 24h check is left as an
    unchanged backstop, not replaced, for whenever this one is disabled or the
    funding API call keeps failing for a symbol."""
    if not FUNDING_AWARE_TIMEOUT_ENABLED:
        return

    active = list_active_trades() or {}
    if not isinstance(active, dict) or not active:
        return

    try:
        positions_payload = executor.get_positions()
    except Exception as exc:
        print(f"Warning: failed to fetch positions for funding-aware timeout: {exc}")
        return

    for symbol, trade in active.items():
        if not isinstance(trade, dict):
            continue
        if (trade.get("meta") or {}).get("source") != "BOT_RECOMMENDED":
            continue

        meta = trade.get("meta") or {}
        if meta.get("be_moved"):
            continue  # already past TP1 - manage_runner_exits owns this trade now

        try:
            opened_dt = datetime.fromisoformat(str(trade.get("opened_at")).replace("Z", "+00:00"))
            held_hours = (datetime.now(UTC) - opened_dt).total_seconds() / 3600.0
        except Exception:
            continue
        if held_hours < FUNDING_AWARE_TIMEOUT_HOURS - (FUNDING_AWARE_CHECK_LEAD_MINUTES / 60.0):
            continue

        side = str(trade.get("side") or "").upper()
        position_side = "LONG" if side in ("LONG", "BUY") else "SHORT"
        close_side = "SELL" if position_side == "LONG" else "BUY"
        entry_price = _safe_float(trade.get("entry_price"))

        current_qty = _current_position_quantity(positions_payload, symbol, position_side)
        if current_qty <= 0:
            continue  # already closed on-exchange - reconcile_trade_journal picks it up

        snapshot = _refresh_funding_snapshot(executor.client, symbol, trade)
        if not snapshot:
            continue

        reason = _evaluate_funding_timing(
            position_side, snapshot.get("last_funding_rate") or 0.0,
            snapshot["next_funding_time"], held_hours, time.time() * 1000.0,
        )
        if not reason:
            continue

        try:
            market_price = _extract_ticker_price(executor.client.get_ticker(symbol))
        except Exception:
            market_price = None
        if not market_price or not _is_sane_runner_price(entry_price, market_price):
            continue

        try:
            executor.place_market_partial_close(
                symbol=symbol, side=close_side, position_side=position_side, quantity=current_qty,
            )
            _cancel_open_stop_orders(executor, symbol, position_side)
            close_trade(
                symbol, exit_price=market_price, quantity=current_qty, reason=reason,
                close_meta={"sync": "funding_aware_timeout", "funding_snapshot": snapshot, "held_hours": held_hours},
            )
            print(f"Funding-aware close for {symbol}: {reason} (held {held_hours:.1f}h, rate {snapshot.get('last_funding_rate')})")
        except Exception as exc:
            print(f"Warning: failed to close {symbol} on funding-aware timeout: {exc}")


def manage_stale_pretp1_positions(executor: TradeExecutor) -> None:
    """2026-08-08: closes a bot-opened position early if it's been open past
    MAX_HOLD_BEFORE_TP1_HOURS without reaching TP1 AND the market has stalled
    (not trending in the position's favor) - avoids holding a going-nowhere
    position indefinitely. Only acts on trades that haven't reached TP1 yet
    (meta.be_moved falsy); manage_runner_exits owns everything past that point."""
    active = list_active_trades() or {}
    if not isinstance(active, dict) or not active:
        return

    try:
        positions_payload = executor.get_positions()
    except Exception as exc:
        print(f"Warning: failed to fetch positions for stale-position management: {exc}")
        return

    for symbol, trade in active.items():
        if not isinstance(trade, dict):
            continue
        if (trade.get("meta") or {}).get("source") != "BOT_RECOMMENDED":
            continue

        meta = trade.get("meta") or {}
        if meta.get("be_moved"):
            continue  # already past TP1 - manage_runner_exits owns this trade now

        try:
            opened_dt = datetime.fromisoformat(str(trade.get("opened_at")).replace("Z", "+00:00"))
            held_seconds = (datetime.now(UTC) - opened_dt).total_seconds()
        except Exception:
            continue
        if held_seconds < MAX_HOLD_BEFORE_TP1_HOURS * 3600:
            continue

        side = str(trade.get("side") or "").upper()
        position_side = "LONG" if side in ("LONG", "BUY") else "SHORT"
        close_side = "SELL" if position_side == "LONG" else "BUY"
        entry_price = _safe_float(trade.get("entry_price"))

        current_qty = _current_position_quantity(positions_payload, symbol, position_side)
        if current_qty <= 0:
            continue  # already closed on-exchange - reconcile_trade_journal picks it up

        try:
            market_price = _extract_ticker_price(executor.client.get_ticker(symbol))
        except Exception:
            market_price = None
        if not market_price or not _is_sane_runner_price(entry_price, market_price):
            continue

        snapshot = _refresh_runner_indicator_snapshot(executor.client, symbol, trade)
        if not snapshot:
            continue
        regime = str(snapshot.get("market_regime") or "")
        favorable_regime = "TREND_UP" if position_side == "LONG" else "TREND_DOWN"
        if regime == favorable_regime:
            continue  # still developing in our favor, even if slowly - don't cut it

        try:
            executor.place_market_partial_close(
                symbol=symbol, side=close_side, position_side=position_side, quantity=current_qty,
            )
            _cancel_open_stop_orders(executor, symbol, position_side)
            close_trade(
                symbol, exit_price=market_price, quantity=current_qty, reason="timeout_exit",
                close_meta={"sync": "stale_position_timeout", "snapshot": snapshot, "held_seconds": held_seconds},
            )
            print(f"Timeout exit for {symbol}: held {held_seconds / 3600:.1f}h without reaching TP1, regime={regime or 'unknown'}")
        except Exception as exc:
            print(f"Warning: failed to close {symbol} on timeout exit: {exc}")


def manage_doom_stop(executor: TradeExecutor) -> None:
    """2026-08-28 "doom-stop" - early exit for a pre-TP1 position already showing
    a clear, early loss (>=DOOM_STOP_LOSS_PCT) AND price on the wrong side of
    ema20 - see DOOM_STOP_ENABLED's config.py comment for the rationale and the
    safety note on why it defaults False. Only acts on trades that haven't
    reached TP1 yet (meta.be_moved falsy), same population as
    manage_stale_pretp1_positions, whose helper set this reuses directly."""
    if not DOOM_STOP_ENABLED:
        return

    active = list_active_trades() or {}
    if not isinstance(active, dict) or not active:
        return

    try:
        positions_payload = executor.get_positions()
    except Exception as exc:
        print(f"Warning: failed to fetch positions for doom-stop: {exc}")
        return

    for symbol, trade in active.items():
        if not isinstance(trade, dict):
            continue
        if (trade.get("meta") or {}).get("source") != "BOT_RECOMMENDED":
            continue

        meta = trade.get("meta") or {}
        if meta.get("be_moved"):
            continue  # already past TP1 - nothing left to doom-stop protect against

        try:
            opened_dt = datetime.fromisoformat(str(trade.get("opened_at")).replace("Z", "+00:00"))
            held_seconds = (datetime.now(UTC) - opened_dt).total_seconds()
        except Exception:
            continue
        if held_seconds < DOOM_STOP_MIN_HOLD_SECONDS:
            continue  # avoid firing on entry-price/slippage noise

        side = str(trade.get("side") or "").upper()
        position_side = "LONG" if side in ("LONG", "BUY") else "SHORT"
        close_side = "SELL" if position_side == "LONG" else "BUY"
        entry_price = _safe_float(trade.get("entry_price"))
        if entry_price <= 0:
            continue

        current_qty = _current_position_quantity(positions_payload, symbol, position_side)
        if current_qty <= 0:
            continue  # already closed on-exchange - reconcile_trade_journal picks it up

        try:
            market_price = _extract_ticker_price(executor.client.get_ticker(symbol))
        except Exception:
            market_price = None
        if not market_price or not _is_sane_runner_price(entry_price, market_price):
            continue

        adverse_pct = (
            (entry_price - market_price) / entry_price * 100.0
            if position_side == "LONG"
            else (market_price - entry_price) / entry_price * 100.0
        )
        if adverse_pct < DOOM_STOP_LOSS_PCT:
            continue

        snapshot = _refresh_runner_indicator_snapshot(executor.client, symbol, trade)
        if not snapshot:
            continue
        ema20 = _safe_float(snapshot.get("ema20"))
        price = _safe_float(snapshot.get("price")) or market_price
        if ema20 <= 0:
            continue
        buffer = ema20 * (DOOM_STOP_EMA_BUFFER_PCT / 100.0)
        wrong_side = (price < ema20 - buffer) if position_side == "LONG" else (price > ema20 + buffer)
        if not wrong_side:
            continue

        try:
            executor.place_market_partial_close(
                symbol=symbol, side=close_side, position_side=position_side, quantity=current_qty,
            )
            _cancel_open_stop_orders(executor, symbol, position_side)
            close_trade(
                symbol, exit_price=market_price, quantity=current_qty, reason="doom_stop",
                close_meta={"sync": "doom_stop", "snapshot": snapshot, "adverse_pct": round(adverse_pct, 3), "held_seconds": held_seconds},
            )
            print(f"Doom-stop exit for {symbol}: {adverse_pct:.2f}% adverse, wrong side of EMA20 ({price} vs {ema20})")
        except Exception as exc:
            print(f"Warning: failed to close {symbol} on doom-stop: {exc}")


def estimate_net_profit_at_target(entry_price: float, target_price: float, quantity: float, hold_hours: float = 8.0) -> float:
    """Gross profit at a price target minus round-trip costs (open fee + close
    fee + one assumed funding period) - DEMO_TAKER_FEE_PCT/DEMO_FUNDING_RATE_PCT_PER_8H
    are documented as the real BingX rates (config.py), just named for their
    current demo-only consumer. hold_hours defaults to one funding interval (8h) -
    a flat, conservative estimate, not a per-trade duration prediction."""
    entry_price = _safe_float(entry_price)
    target_price = _safe_float(target_price)
    quantity = _safe_float(quantity)
    if entry_price <= 0 or target_price <= 0 or quantity <= 0:
        return 0.0
    entry_notional = entry_price * quantity
    exit_notional = target_price * quantity
    gross_profit = abs(target_price - entry_price) * quantity
    open_fee = entry_notional * (DEMO_TAKER_FEE_PCT / 100.0)
    close_fee = exit_notional * (DEMO_TAKER_FEE_PCT / 100.0)
    funding = entry_notional * (DEMO_FUNDING_RATE_PCT_PER_8H / 100.0) * (hold_hours / 8.0)
    return gross_profit - open_fee - close_fee - funding


def execute_open_action(executor: TradeExecutor, coin: Dict[str, Any], account_info: Dict[str, Any], symbol_limits: Dict[str, Dict[str, Any]]) -> bool:
    symbol = coin.get("symbol")
    if not symbol:
        return False

    if symbol_in_sl_cooldown(symbol, load_trade_log()):
        _record_open_failure(symbol, coin, "sl_cooldown", f"symbol stopped out within the last {SYMBOL_SL_COOLDOWN_SECONDS // 3600}h")
        print(f"Skip open for {symbol}: still in cooldown after a recent SL close")
        return False

    if not _ai_provider_ready():
        status = get_ai_integration_status()
        print(
            f"Note: paid AI provider not ready for {symbol} real-order placement "
            f"(provider={status.get('provider')}, enabled={status.get('enabled')}, has_key={status.get('has_api_key')}) - "
            "proceeding anyway, AI is a consultant not a gate"
        )

    try:
        live_positions_payload = executor.get_positions()
        live_positions = _extract_positions_list(live_positions_payload)
        open_count = len(live_positions)

        # 2026-08-21: hard ceiling mirroring demo_engine's DEMO_MAX_OPEN_POSITIONS
        # cap - unconditional (not score/RR-bypassable like the soft gate below),
        # since autonomous real trading now opens with no manual checkpoint.
        if open_count >= REAL_MAX_OPEN_POSITIONS:
            _record_open_failure(symbol, coin, "risk_guard", f"at hard position cap ({REAL_MAX_OPEN_POSITIONS})")
            print(f"Skip open for {symbol}: at hard position cap ({REAL_MAX_OPEN_POSITIONS})")
            return False

        # Refetch balance fresh rather than trusting the cycle-start snapshot, which can be
        # up to SCAN_INTERVAL seconds stale if multiple positions open within one scan cycle.
        try:
            fresh_balance = executor.get_balance()
            fresh_account_info = extract_account_info(fresh_balance, live_positions_payload)
        except Exception as exc:
            print(f"Warning: failed to refresh balance for {symbol} margin check, using last known snapshot: {exc}")
            fresh_account_info = account_info

        # Dynamic capacity by market quality and margin, not a fixed max-trades count.
        free_margin = _safe_float(fresh_account_info.get("free_margin"))
        balance = _safe_float(fresh_account_info.get("account_balance"))
        margin_ratio = (free_margin / balance) if balance > 0 else 0.0
        signal_rr = _safe_float(coin.get("rr"))
        final_score = _safe_float(coin.get("final_score"))

        if balance > 0:
            if margin_ratio < 0.16:
                _record_open_failure(symbol, coin, "risk_guard", f"low free margin ratio {margin_ratio:.2f}")
                print(f"Skip open for {symbol}: low free margin ratio {margin_ratio:.2f}")
                return False
            # RR sub-checks below stay well under the new ~2.4 ceiling (2-TP + trailing-
            # runner redesign - fixed TP1 RR1.3, informational TP2 anchor RR2.0) so
            # FinalScore stays the actual binding condition here, not RR, which these
            # were never meant to gate on alone. 2026-08-07: keyed off FinalScore
            # instead of raw confidence - confidence stays strategy-internal now.
            if margin_ratio < 0.24 and (final_score < HIGH_SCORE_ENTRY_ZONE_BYPASS or signal_rr < 1.35):
                _record_open_failure(symbol, coin, "risk_guard", "margin tight, signal quality insufficient")
                print(f"Skip open for {symbol}: margin tight, need stronger setup")
                return False

        if open_count >= 30 and (final_score < HIGH_SCORE_POSITION_GUARD_BYPASS or signal_rr < 1.2):
            _record_open_failure(symbol, coin, "risk_guard", "too many simultaneous positions for current signal quality")
            print(f"Skip open for {symbol}: too many simultaneous positions for current signal quality")
            return False

        for pos in live_positions:
            if str(pos.get("symbol")) != symbol:
                continue
            pos_qty = abs(_safe_float(pos.get("positionAmt") or pos.get("availableAmt") or pos.get("size")))
            if pos_qty > 0:
                _record_open_failure(symbol, coin, "position_check", "position already exists")
                print(f"Skip open for {symbol}: position already exists")
                return False
    except Exception as exc:
        # Fail-closed: a broken positions/balance read means the hard position
        # cap and the duplicate-position check above never ran - opening anyway
        # could stack a second order on an existing position. Skipping one
        # candidate costs nothing; an unguarded real order can.
        _record_open_failure(symbol, coin, "risk_guard", f"pre-open validation failed: {exc}")
        print(f"Skip open for {symbol}: pre-open validation failed ({exc})")
        return False

    risk_data = coin.get("risk_data", {}) or {}
    quantity = None

    market_price = None
    try:
        ticker_payload = executor.client.get_ticker(symbol)
        market_price = _extract_ticker_price(ticker_payload)
    except Exception:
        market_price = None

    entry_price = coin.get("entry")
    # Size off the freshly-refetched balance (fetched above for the margin
    # check), not the cycle-start snapshot - when several positions open in
    # one scan cycle, the snapshot overstates what's actually left.
    balance_value = fresh_account_info.get("account_balance")
    try:
        entry_price_f = float(entry_price)
        balance_f = float(balance_value)
    except Exception:
        entry_price_f = 0.0
        balance_f = 0.0

    # 2026-08-13: execution_entry_price now always prefers the live ticker price
    # (market_price, fetched just above) over the scan-time signal price. Found via
    # forensic analysis of 56 demo trades stopped out before TP1: SL/TP were already
    # anchored to market_price (level_anchor_price below) while the recorded entry
    # stayed on the older scan price whenever the two differed by under the 3%
    # stale-entry threshold - a routine gap in a fast market, not an edge case.
    # That mismatch measured risk and reward off two different prices, corrupting
    # the intended TP1_RR=1.3 (real cases found as low as RR 0.10 to TP1) for
    # reasons having nothing to do with the signal itself. Entry, SL and TP now
    # all anchor to the same fresh price whenever one is available; only fall
    # back to the scan price if the ticker call itself failed.
    execution_entry_price = float(market_price) if market_price else entry_price_f
    if execution_entry_price <= 0:
        execution_entry_price = entry_price_f

    if market_price and entry_price_f > 0:
        deviation_pct = abs(entry_price_f - market_price) / market_price * 100.0
        if deviation_pct > MAX_ENTRY_DEVIATION_TO_OPEN_PCT:
            print(
                f"Warning: large stale deviation for {symbol}: {deviation_pct:.2f}% "
                f"> {MAX_ENTRY_DEVIATION_TO_OPEN_PCT}%, opening by market anchor"
            )

    # 2026-08-21: leverage now derived from the real stop distance
    # (risk_sizing.py), not a flat DEFAULT_LEVERAGE for every symbol - this is
    # the same formula demo_engine.open_demo_trade already validated (that
    # module's own 2026-08-16 bugfix comment explains why sizing off a real
    # entry/sl distance matters, not an ATR-only estimate), now ported to the
    # real order path for autonomous-trading parity. Falls back to the old
    # flat default only when a natural stop % or FinalScore isn't available.
    final_score = _safe_float(coin.get("final_score"))
    natural_stop_pct = risk_sizing.natural_sl_distance_pct(execution_entry_price, coin.get("sl"))
    computed_leverage = None
    if natural_stop_pct and final_score > 0:
        target_risk_pct = risk_sizing.target_margin_risk_pct(
            final_score, FINAL_SCORE_TIER1, FINAL_SCORE_TIER2, FINAL_SCORE_TIER3
        )
        symbol_max_leverage = (symbol_limits.get(symbol) or {}).get("max_leverage") or DEFAULT_LEVERAGE
        computed_leverage = risk_sizing.recommended_leverage(natural_stop_pct, target_risk_pct, symbol_max_leverage)
    if computed_leverage:
        leverage = normalize_leverage(symbol, int(computed_leverage), symbol_limits)
    else:
        leverage = normalize_leverage(symbol, DEFAULT_LEVERAGE, symbol_limits)

    if execution_entry_price > 0 and balance_f > 0:
        # 2026-08-21: margin is a fixed % of balance (POSITION_SIZE_PERCENT),
        # notional flexes with whatever leverage came out above - a volatile
        # symbol earning lower leverage gets a smaller position, not the same
        # exposure squeezed through more margin (mirrors demo_engine's
        # identical margin formula exactly). No POSITION_NOTIONAL_TARGET_USD
        # cap here anymore - demo has no such cap either, and it would have
        # silently under-sized positions once the balance grows past ~$100-200.
        margin_amount = balance_f * (POSITION_SIZE_PERCENT / 100.0)
        notional = margin_amount * leverage
        quantity = notional / execution_entry_price

    if quantity is None:
        recalculated = calculate_risk_metrics(
            balance=account_info.get("account_balance") or 0,
            entry_price=execution_entry_price,
            stop_loss=coin.get("sl"),
            leverage=leverage,
            risk_percent=RISK_PER_TRADE,
        )
        quantity = recalculated.get("position_size")
        coin["risk_data"] = recalculated
    else:
        coin["risk_data"] = {
            "recommended_leverage": leverage,
            "recommended_depo_percent": POSITION_SIZE_PERCENT,
            "position_size": round(float(quantity), 8),
            "risk_amount": None,
            "planned_notional_usd": round(float(notional), 4),
        }

    quantity = normalize_quantity(symbol, quantity, symbol_limits)

    if quantity is None or quantity <= 0:
        _record_open_failure(symbol, coin, "sizing", f"invalid quantity={quantity}")
        print(f"Cannot open {symbol}: invalid quantity={quantity}")
        return False

    tp1_price = _safe_float(coin.get("tp1"))
    if tp1_price > 0:
        expected_net_profit = estimate_net_profit_at_target(execution_entry_price, tp1_price, quantity)
        if expected_net_profit < MIN_EXPECTED_NET_PROFIT_USDT:
            _record_open_failure(
                symbol, coin, "cost_gate",
                f"expected net profit ${expected_net_profit:.2f} < ${MIN_EXPECTED_NET_PROFIT_USDT:.2f}",
            )
            print(
                f"Skip open for {symbol}: expected net profit at TP1 (${expected_net_profit:.2f}) "
                f"below minimum (${MIN_EXPECTED_NET_PROFIT_USDT:.2f}) after fees/funding"
            )
            return False

    signal = str(coin.get("signal") or "").upper()
    leverage_side = "LONG" if signal in ("LONG", "BUY") else "SHORT"

    # 2026-08-25: retrospective audit (replayed Setup Engine against all 167
    # real trades on real historical klines at the exact entry instant) found
    # 6/6 real LONG opens where Setup Engine independently read the OPPOSITE
    # direction - and all 6 lost - even though the DISAGREE gate up in
    # _maybe_dispatch_real had already checked and passed every one of them.
    # Root cause: that earlier check runs against a ticker price fetched
    # BEFORE this function's own get_positions()/get_balance() calls, while
    # execution_entry_price above comes from a SEPARATE, later get_ticker()
    # call - during a fast move (exactly what a false-breakout setup is) the
    # gap between those two price snapshots is enough for the structural read
    # to flip after the earlier check already passed. demo_engine.open_demo_trade
    # never has this gap (its disagree check runs against the same
    # execution_entry_price it just computed, no calls in between) - this
    # closes the same gap on the real path by checking again here, against
    # the exact price that's about to be used for the order. Deliberately
    # additive: the earlier check in _maybe_dispatch_real stays as a cheap
    # pre-filter that avoids this function's heavier balance/position calls
    # for obviously-bad candidates; this is the authoritative final gate.
    if SETUP_DISAGREEMENT_GATE_ENABLED and demo_engine._setup_engine_disagrees(
        symbol, executor.client, leverage_side, execution_entry_price, coin.get("atr"), coin.get("volume_ratio")
    ):
        _record_open_failure(symbol, coin, "setup_disagreement", "Setup Engine disagrees at execution-time price")
        print(f"Skip open for {symbol}: Setup Engine disagrees with {leverage_side} at execution-time price")
        return False

    try:
        executor.set_leverage(symbol, leverage, position_side=leverage_side)
    except Exception as exc:
        print(f"Warning: failed to set leverage for {symbol}: {exc}")
        if isinstance(exc, BingXAPIError) and isinstance(exc.payload, dict):
            req = exc.payload.get("_request")
            if req:
                print(f"Leverage request context: {req}")

    try:
        order = executor.place_market_order(
            symbol=symbol,
            side=signal,
            quantity=quantity,
            leverage=leverage,
            position_mode="hedge",
        )
    except Exception as exc:
        if isinstance(exc, BingXAPIError):
            message = str(exc.message or exc)
            lowered = message.lower()
            if "temporarily disabled" in lowered and "api" in lowered:
                block_symbol_orders(symbol, reason=message)
                _record_open_failure(symbol, coin, "exchange_api_block", message)
                print(f"Skip open for {symbol}: exchange temporary API block")
                return False

            _record_open_failure(symbol, coin, "order", str(exc))
        print(f"Failed to place order for {symbol}: {exc}")
        if isinstance(exc, BingXAPIError) and isinstance(exc.payload, dict):
            req = exc.payload.get("_request")
            if req:
                print(f"Order request context: {req}")
        return False

    stop_loss = coin.get("sl")
    position_side = "LONG" if signal in ("LONG", "BUY") else "SHORT"
    close_side = "SELL" if position_side == "LONG" else "BUY"

    # Same value as execution_entry_price now by construction (both prefer
    # market_price) - kept as its own name only because _sanitize_sl_price's
    # signature calls it "anchor_price".
    level_anchor_price = execution_entry_price

    signal_sl_price = _sanitize_sl_price(position_side, float(level_anchor_price or 0.0), stop_loss, market_price)
    active_sl_price = signal_sl_price
    sl_placed = False

    if active_sl_price is not None:
        try:
            sl_order = executor.place_stop_market_close(
                symbol=symbol,
                side=close_side,
                position_side=position_side,
                stop_price=active_sl_price,
                quantity=quantity,
                working_type="MARK_PRICE",
            )
            print(f"SL order placed for {symbol}: {sl_order}")
            sl_placed = True
        except Exception as exc:
            print(f"Warning: failed to place SL for {symbol}: {exc}")
            if isinstance(exc, BingXAPIError) and isinstance(exc.payload, dict):
                req = exc.payload.get("_request")
                if req:
                    print(f"SL request context: {req}")

            # Fallback for strict stop-side validation on fast markets.
            if isinstance(exc, BingXAPIError) and str(exc.code) == "110411" and market_price:
                try:
                    retry_sl = round(market_price * (0.995 if position_side == "LONG" else 1.005), 6)
                    sl_order = executor.place_stop_market_close(
                        symbol=symbol,
                        side=close_side,
                        position_side=position_side,
                        stop_price=retry_sl,
                        quantity=quantity,
                        working_type="MARK_PRICE",
                    )
                    print(f"SL fallback order placed for {symbol}: {sl_order}")
                    active_sl_price = retry_sl
                    sl_placed = True
                except Exception as retry_exc:
                    print(f"Warning: SL fallback failed for {symbol}: {retry_exc}")
                    if isinstance(retry_exc, BingXAPIError) and isinstance(retry_exc.payload, dict):
                        req = retry_exc.payload.get("_request")
                        if req:
                            print(f"SL fallback request context: {req}")

    # Risk-anchor for TP targets always reflects the intended SL distance, even if the
    # live SL order failed to place - the reward:risk ratio shouldn't shrink just because
    # the exchange rejected the stop order.
    tp_risk_anchor = signal_sl_price if signal_sl_price is not None else active_sl_price

    sl_missing = active_sl_price is not None and not sl_placed
    if sl_missing:
        print(f"CRITICAL: no live SL order for {symbol} - position is unprotected on the exchange")
        try:
            send_message(f"⚠️ {symbol}: позицію відкрито, але SL НЕ встановлено на біржі! Перевірте вручну.")
        except Exception:
            pass
        # Don't journal a stop_loss price that doesn't actually exist on the exchange.
        active_sl_price = None

    entry_anchor = float(level_anchor_price or execution_entry_price or 0.0)
    tp_prices = _build_rr_tp_prices(position_side, entry_anchor, tp_risk_anchor or 0.0)
    tp_prices = _enforce_min_tp1_distance(position_side, entry_anchor, tp_prices)

    if all(tp_prices.get(k) is None for k in ("tp1", "tp2", "tp3", "tp4")):
        raw_tp_prices = {
            "tp1": coin.get("tp1"),
            "tp2": coin.get("tp2"),
            "tp3": coin.get("tp3"),
            "tp4": coin.get("tp4"),
        }
        tp_prices = _build_distinct_tp_prices(position_side, entry_anchor, raw_tp_prices)
        tp_prices = _enforce_min_tp1_distance(position_side, entry_anchor, tp_prices)
    tp_quantities = build_tp_quantities(symbol, quantity, symbol_limits)
    tp_orders: Dict[str, Any] = {}
    tp1_price = tp_prices.get("tp1")
    tp1_qty = float(tp_quantities.get("tp1") or 0.0)
    if tp1_price is not None and tp1_qty > 0:
        if market_price:
            if position_side == "LONG" and float(tp1_price) <= market_price:
                tp1_price = round(market_price * 1.005, 6)
            elif position_side == "SHORT" and float(tp1_price) >= market_price:
                tp1_price = round(market_price * 0.995, 6)
        try:
            tp1_order = executor.place_take_profit_trigger_close(
                symbol=symbol,
                side=close_side,
                position_side=position_side,
                stop_price=tp1_price,
                quantity=tp1_qty,
                working_type="MARK_PRICE",
            )
            tp_orders["tp1"] = {
                "price": tp1_price,
                "quantity": tp1_qty,
                "type": "TAKE_PROFIT_TRIGGER",
                "order": tp1_order,
            }
            print(f"TP1 trigger TP order placed for {symbol}: qty={tp1_qty}, trigger={tp1_price}, response={tp1_order}")
        except Exception as exc:
            print(f"Warning: failed to place TP1 for {symbol}: {exc}")
            if isinstance(exc, BingXAPIError) and isinstance(exc.payload, dict):
                req = exc.payload.get("_request")
                if req:
                    print(f"TP1 request context: {req}")

    # TP2 (the "runner") deliberately never gets a real trigger order - it's managed
    # dynamically after TP1 fills (ATR trailing stop + momentum-loss early exit, see
    # manage_runner_exits) instead of sitting at a fixed price. tp3/tp4 are always None
    # now (see calculate_trade_levels) so nothing is placed for them either.
    partial_tp_plan: Dict[str, Any] = {}
    runner_qty = float(tp_quantities.get("tp2") or 0.0)
    runner_meta = {
        "qty_initial": round(runner_qty, 8),
        "price_anchor": tp_prices.get("tp2"),
        "trailing": {"active": False, "extreme_price": None, "stop_price": None, "last_update_at": 0.0},
        "momentum": {"last_check_at": 0.0, "snapshot": None},
    }

    order_id = order.get("orderId") or order.get("order_id")
    open_trade(
        symbol=symbol,
        side=coin.get("signal"),
        entry_price=execution_entry_price,
        quantity=quantity,
        stop_loss=active_sl_price,
        take_profits={
            "tp1": tp_prices.get("tp1"),
            "tp2": tp_prices.get("tp2"),
            "tp3": tp_prices.get("tp3"),
            "tp4": tp_prices.get("tp4"),
        },
        leverage=leverage,
        position_mode="hedge",
        order_id=order_id,
        account_info=account_info,
        risk_data=coin.get("risk_data"),
        meta={
            "source": "BOT_RECOMMENDED",
            "signal_reason": coin.get("reason"),
            "signal_confidence": coin.get("confidence"),
            "signal_trust_score": coin.get("trust_score"),
            "strategy": coin.get("strategy_id"),
            "market_regime": coin.get("market_regime"),
            "tp_split_pcts": list(TP_SPLIT_PCTS),
            "tp_orders": tp_orders,
            "partial_tp_plan": partial_tp_plan,
            "runner": runner_meta,
            "sl_missing": sl_missing,
            "be_moved": False,
            # 2026-08-08 entry-quality Phase 1 - snapshot of the signal context at
            # open time, carried through coin_memory's trade_context to close time
            # so the outcome can be correlated with it (coin_memory._apply_open_event/
            # _apply_realized_event). Purely additive data collection, no decision
            # anywhere reads this yet.
            "entry_snapshot": {
                "strategy_id": coin.get("strategy_id"),
                "market_regime": coin.get("market_regime"),
                "ema_trend": coin.get("ema_trend"),
                "rsi": coin.get("rsi"),
                "macd_hist": coin.get("macd_hist"),
                "volume_ratio": coin.get("volume_ratio"),
                "atr_percent": coin.get("atr"),
                # 2026-08-08 Positive Pattern Learning slice - all already computed
                # on coin by this point (scoring loop / scanner), purely additive.
                "final_score": coin.get("final_score"),
                "confidence": coin.get("confidence"),
                "trust_score": coin.get("trust_score"),
                "manipulation_risk": coin.get("manipulation_risk"),
                "body_to_range": coin.get("body_to_range"),
                "wick_to_range": coin.get("wick_to_range"),
                "distance_to_ema20_pct": coin.get("distance_to_ema20_pct"),
                "range_position_pct": coin.get("range_position_pct"),
                # 2026-08-28: which setup family the confluence gate confirmed this
                # trade against - None when CONFLUENCE_GATE_ENABLED=False (never
                # tagged) or the gate wasn't reached this way. Drives family-tiered
                # exits (FAMILY_TIERED_EXITS_ENABLED) - see manage_runner_exits.
                "setup_family": (coin.get("setup_confirmation") or {}).get("setup_family"),
                "structural_rr": (coin.get("setup_confirmation") or {}).get("structural_rr"),
            },
        },
        signal_timestamp=coin.get("signal_timestamp"),
        signal_entry_price=coin.get("entry"),
    )

    _clear_open_failure(symbol)
    return True


def process_callback_updates(
    executor: TradeExecutor,
    account_info: Dict[str, Any],
    symbol_limits: Dict[str, Dict[str, Any]],
    update_offset: Optional[int],
    timeout: int = 5,
) -> Optional[int]:
    updates = get_updates(offset=update_offset, timeout=timeout)
    if not isinstance(updates, list):
        return update_offset

    for update in updates:
        update_offset = max(update_offset or 0, update.get("update_id", 0) + 1)
        message = update.get("message")
        if isinstance(message, dict):
            # Nothing here checked the sender before this fix - any Telegram user who
            # discovers the bot could trigger /stats or /ai on demand. The reply always
            # goes to CHAT_ID regardless (send_message hardcodes it), but the trigger
            # itself was open to anyone; only messages from the owner's own chat proceed.
            if str(message.get("chat", {}).get("id") or "") != str(CHAT_ID):
                continue

            text = str(message.get("text") or "").strip()
            normalized_text = text.split("@", 1)[0].lower() if text.startswith("/") else text.lower()
            stats_command = normalized_text.startswith("/stats") or normalized_text.startswith("stats")
            if stats_command:
                arg = normalized_text.split(None, 1)[1].strip() if len(normalized_text.split(None, 1)) > 1 else ""
                try:
                    if arg == "demo":
                        send_message(_format_demo_stats_message())
                    elif arg in ("trading", "real"):
                        send_message(_format_stats_message(account_info))
                    else:
                        send_message("<b>Статистика</b> - обери:", reply_markup=make_stats_buttons())
                except Exception as exc:
                    print(f"Warning: failed to send stats message: {exc}")
                continue
            if normalized_text in ("/control", "control"):
                try:
                    real_state = "🔴 зупинено" if real_trading_state.is_paused() else "🟢 активно"
                    demo_state = "🔴 зупинено" if demo_trade_manager.is_paused() else "🟢 активно"
                    send_message(
                        f"<b>Керування новими позиціями</b>\nРеал: {real_state}\nДемо: {demo_state}",
                        reply_markup=make_control_buttons(),
                    )
                except Exception as exc:
                    print(f"Warning: failed to send control message: {exc}")
                continue
            if normalized_text in ("/ai", "ai"):
                try:
                    status = get_ai_integration_status()
                    ready_label = "YES" if status.get("ready") else "NO"
                    enabled_label = "YES" if status.get("enabled") else "NO"
                    key_label = "YES" if status.get("has_api_key") else "NO"
                    lines = [
                        "<b>AI Integration Status</b>",
                        f"Provider: <code>{status.get('provider') or '-'}</code>",
                        f"Enabled: <b>{enabled_label}</b>",
                        f"API key set: <b>{key_label}</b>",
                        f"Model: <code>{status.get('model') or '-'}</code>",
                        f"Key: <code>{status.get('api_key_masked') or '-'}</code>",
                        f"Ready: <b>{ready_label}</b>",
                    ]
                    send_message("\n".join(lines))
                except Exception as exc:
                    print(f"Warning: failed to send AI status message: {exc}")
                continue

        callback_query = update.get("callback_query")
        if not callback_query:
            continue

        # Same authorization gate as the message branch above - a button press only
        # ever originates from a message the bot itself sent into the owner's chat, so
        # this check re-verifies that chat, not the (unauthenticated) button pressed.
        if str((callback_query.get("message") or {}).get("chat", {}).get("id") or "") != str(CHAT_ID):
            continue

        callback_id = callback_query.get("id")
        data = callback_query.get("data")

        if data in ("pause_real", "resume_real", "pause_demo", "resume_demo"):
            try:
                paused = data.startswith("pause_")
                if data.endswith("_real"):
                    real_trading_state.set_paused(paused)
                    label = "Реал"
                else:
                    demo_trade_manager.set_paused(paused)
                    label = "Демо"
                status = "зупинено ⏸" if paused else "відновлено ▶️"
                if callback_id:
                    answer_callback_query(callback_id, text=f"{label}: нові позиції {status}")
                send_message(f"<b>{label}</b>: нові позиції {status}. Відкриті позиції керуються як завжди.")
            except Exception as exc:
                print(f"Warning: failed to toggle pause from button: {exc}")
            continue

        if data in ("stats_demo", "stats_real"):
            try:
                if data == "stats_demo":
                    send_message(_format_demo_stats_message())
                else:
                    send_message(_format_stats_message(account_info))
                if callback_id:
                    answer_callback_query(callback_id, text="Статистика надіслана")
            except Exception as exc:
                print(f"Warning: failed to send stats message from button: {exc}")
            continue

        action, token = parse_callback_data(data)
        payload_record = load_callback_payload(token) if token else None
        if not payload_record or not callback_id:
            if callback_id:
                answer_callback_query(callback_id, text="Дані зникли або прострочені", show_alert=True)
            continue

        stored_action = payload_record.get("action")
        payload = payload_record.get("payload", {}) if isinstance(payload_record, dict) else {}
        created_at = int(payload_record.get("created_at") or 0) if isinstance(payload_record, dict) else 0
        if stored_action:
            action = stored_action

        if action == "close_position":
            close_symbol = payload.get("symbol") or "невідомий символ"
            close_book = payload.get("book") or "real"
            if token:
                remove_callback_payload(token)  # one tap, one close - avoid a double-tap firing twice
            try:
                toast = _manual_close_from_telegram(executor, close_symbol, close_book)
                answer_callback_query(callback_id, text=toast)
                send_message(f"✅ {toast}")
            except Exception as exc:
                print(f"Warning: failed to close {close_symbol} from Telegram button: {exc}")
                answer_callback_query(callback_id, text=f"Не вдалось закрити {close_symbol}: {exc}", show_alert=True)
            continue

        coin = payload.get("coin", {}) if isinstance(payload, dict) else {}
        symbol = coin.get("symbol") or "невідомий символ"

        if action == "open" and created_at > 0:
            age = int(time.time()) - created_at
            if age > CALLBACK_MAX_AGE_SECONDS:
                answer_callback_query(
                    callback_id,
                    text=f"Сигнал застарів ({age // 60} хв). Обери новий.",
                    show_alert=True,
                )
                if token:
                    remove_callback_payload(token)
                continue

        if action == "skip":
            log_skip(token, coin)
            answer_callback_query(callback_id, text=f"Пропущено {symbol}")
            if token:
                remove_callback_payload(token)
        elif action == "open":
            opened = execute_open_action(executor, coin, account_info, symbol_limits)
            if opened:
                answer_callback_query(callback_id, text=f"Відкрито позицію {symbol}")
                if token:
                    remove_callback_payload(token)
            else:
                reset_symbol(symbol)
                answer_callback_query(callback_id, text=f"Не вдалося відкрити {symbol}", show_alert=True)
        else:
            answer_callback_query(callback_id, text="Невідома дія", show_alert=True)

    return update_offset


def wait_with_callback_polling(
    seconds: int,
    executor: TradeExecutor,
    account_info: Dict[str, Any],
    symbol_limits: Dict[str, Dict[str, Any]],
    update_offset: Optional[int],
) -> Optional[int]:
    deadline = time.time() + max(seconds, 0)
    last_be_check = 0.0
    last_learning_check = 0.0
    btc_lag_watchlist = btc_lag_observer.get_watchlist(BTC_LAG_WATCHLIST_SIZE) if BTC_LAG_OBSERVER_ENABLED else []
    while time.time() < deadline:
        update_offset = process_callback_updates(
            executor,
            account_info,
            symbol_limits,
            update_offset,
            timeout=5,
        )
        now = time.time()
        if now - last_be_check >= PARTIAL_TP_CHECK_SECONDS:
            # manage_runner_exits runs before reconcile so a trailing-stop/momentum-exit
            # close gets its specific reason logged instead of reconcile's generic
            # "exchange_position_closed" fallback claiming the zero-qty position first.
            manage_runner_exits(executor)
            manage_funding_aware_timeout(executor)
            manage_stale_pretp1_positions(executor)
            manage_doom_stop(executor)
            _manage_active_trades(executor)
            try:
                demo_engine.check_demo_positions(executor.client)
            except Exception as exc:
                print(f"Demo trading management warning: {exc}")
            try:
                demo_engine.check_demo_positions(executor.client, manager=breakout_shadow_manager)
            except Exception as exc:
                print(f"Breakout shadow management warning: {exc}")
            _check_weekend_trading_transition()
            last_be_check = now
        # 2026-08-23: bigger/more frequent Learning Engine passes during the
        # weekend trading-closed window - see trading_calendar.py and the
        # LEARNING_BATCH_*_WEEKEND config comment for the rationale.
        weekend_closed = trading_calendar.is_weekend_trading_closed()
        learning_interval = LEARNING_BATCH_MIN_INTERVAL_SECONDS_WEEKEND if weekend_closed else LEARNING_BATCH_MIN_INTERVAL_SECONDS
        if LEARNING_ENGINE_ENABLED and now - last_learning_check >= learning_interval:
            try:
                learning_engine.run_learning_batch(
                    executor.client,
                    batch_size=LEARNING_BATCH_SIZE_WEEKEND if weekend_closed else None,
                    time_budget_seconds=LEARNING_BATCH_TIME_BUDGET_SECONDS_WEEKEND if weekend_closed else None,
                )
            except Exception as exc:
                print(f"Learning engine warning: {exc}")
            last_learning_check = now
        if BTC_LAG_OBSERVER_ENABLED:
            try:
                btc_lag_observer.poll(
                    executor.client,
                    watchlist=btc_lag_watchlist,
                    poll_seconds=BTC_LAG_POLL_SECONDS,
                    move_threshold_pct=BTC_LAG_MOVE_THRESHOLD_PCT,
                    horizons_seconds=BTC_LAG_HORIZONS_SECONDS,
                )
            except Exception as exc:
                print(f"BTC lag observer warning: {exc}")
    return update_offset


def main():
    client = BingX()
    executor = TradeExecutor(client)
    symbol_limits = build_symbol_leverage_limits(client)
    update_offset: Optional[int] = None
    try:
        ensure_memory_synced_once()
    except Exception as exc:
        print(f"Warning: failed to sync coin memory from trade log: {exc}")

    while True:
        print("\n========== START SCAN ==========")

        try:
            balance_data = client.get_balance()
        except Exception as exc:
            print(f"Warning: failed to fetch balance data: {exc}")
            balance_data = {}

        try:
            positions_data = client.get_positions()
        except Exception as exc:
            print(f"Warning: failed to fetch positions data: {exc}")
            positions_data = []

        account_info = extract_account_info(balance_data, positions_data)
        sync_positions(positions_data, account_info)
        update_offset = process_callback_updates(executor, account_info, symbol_limits, update_offset)

        def on_scan_progress(_done: int, _total: int, _symbol: str):
            nonlocal update_offset
            # 2026-08-22: the real-trade management helper (incl. auto-breakeven's
            # per-open-trade get_open_orders call) used to run from here too, but
            # that's an unbounded-aggregate cost - N active trades x up to ~30s
            # watchdog each if the endpoint is degraded - and it fired again every
            # PARTIAL_TP_CHECK_SECONDS, so a single slow BingX response could fully
            # stall scan progress for many minutes per pass (live-confirmed: 8 open
            # trades, 40+ minutes of zero scan progress). It already runs once right
            # after every scan finishes and continuously during the idle wait between
            # scans (same principle already applied to demo-position checks, see
            # below) - removing it here loses nothing but the fully-blocking version.
            if not POLL_CALLBACKS_DURING_SCAN:
                return

            # Non-blocking callback polling every N symbols to avoid slowing scan.
            if _done % 50 == 0:
                update_offset = process_callback_updates(
                    executor,
                    account_info,
                    symbol_limits,
                    update_offset,
                    timeout=0,
                )

        # Market Research Engine "missed opportunities" slice (2026-08-10 user
        # review point #6/ТЗ addendum): the scanner already computes a real
        # signal/confidence for every symbol before discarding WAIT ones - this
        # hook just keeps that instead of throwing it away, so Research can see
        # what the OLD pipeline never signaled at all, not only what it signaled
        # but the tier gate rejected (scored_coins already covers that half).
        # Zero extra API calls; only fires when Research Mode is enabled.
        wait_coins: List[Dict[str, Any]] = []
        research_scan_hook = None
        if RESEARCH_MODE_ENABLED:
            def research_scan_hook(symbol, status, analysis, coin):
                if status == "no_signal" and coin is not None:
                    wait_coins.append(coin)

        coins = scan(progress_callback=on_scan_progress, research_hook=research_scan_hook)
        try:
            register_scan_batch(coins)
        except Exception as exc:
            print(f"Warning: failed to persist scan observations: {exc}")
        update_offset = process_callback_updates(
            executor,
            account_info,
            symbol_limits,
            update_offset,
            timeout=0,
        )
        manage_runner_exits(executor)
        manage_funding_aware_timeout(executor)
        manage_stale_pretp1_positions(executor)
        manage_doom_stop(executor)
        _manage_active_trades(executor)
        try:
            demo_engine.check_demo_positions(client)
        except Exception as exc:
            print(f"Demo trading management warning: {exc}")
        # Relative-strength book. rebalance() is a no-op unless the UTC day has
        # turned, so hanging it off the scan loop costs nothing on other passes.
        if RS_STRATEGY_ENABLED:
            try:
                result = rs_engine.rebalance(client, scanner.get_tradeable_symbols(client))
                if not result.get("skipped"):
                    print(f"RS rebalance: {result}")
            except Exception as exc:
                print(f"RS strategy warning: {exc}")
        try:
            demo_engine.check_demo_positions(client, manager=breakout_shadow_manager)
        except Exception as exc:
            print(f"Breakout shadow management warning: {exc}")

        print(f"\nЗнайдено сигналів: {len(coins)}")
        print("\n========== TOP SIGNALS ==========")

        ai_status = get_ai_integration_status()
        print(
            "AI status: "
            f"provider={ai_status.get('provider')} model={ai_status.get('model')} "
            f"enabled={ai_status.get('enabled')} ready={ai_status.get('ready')}"
        )
        if not bool(ai_status.get("ready")):
            print(
                "AI consultant not ready this cycle - Final Score dispatch continues regardless "
                "(demo/training was already independent of AI; the Tier 1 send now proceeds with "
                "a neutral consultant delta too, per the single-source-of-truth rewrite)"
            )

        sent = 0
        relax_send_mode = _is_telegram_test_relax_active()
        relax_remaining = _telegram_test_relax_remaining_minutes() if relax_send_mode else 0
        if relax_send_mode:
            print(
                "Telegram TEST relax mode active: "
                f"~{relax_remaining} min left (pre-send filters only, open rules unchanged)"
            )

        max_signals_this_cycle = SUNDAY_MAX_SIGNALS if time.localtime().tm_wday == 6 else MAX_SIGNALS
        safety_guard = _safety_guard_status()
        perf_stats = summarize_trade_log()
        tier_offset = _dynamic_tier_offset(perf_stats)
        tier1_threshold = FINAL_SCORE_TIER1 + tier_offset
        tier2_threshold = FINAL_SCORE_TIER2 + tier_offset
        tier3_threshold = FINAL_SCORE_TIER3 + tier_offset
        if relax_send_mode:
            tier1_threshold = max(tier3_threshold, tier1_threshold - 10.0)
        print(f"Safety guard: pnlToday={safety_guard.get('daily_bot_realized_pnl'):.2f}")
        print(
            "Performance gate: "
            f"botWR={_safe_float(perf_stats.get('bot_win_rate')):.2f}% "
            f"botPnL={_safe_float(perf_stats.get('bot_realized_profit_usdt')):.2f} "
            f"tiers(1/2/3)={tier1_threshold:.1f}/{tier2_threshold:.1f}/{tier3_threshold:.1f}"
        )
        if safety_guard.get("blocked"):
            print(f"Safety STOP active: {safety_guard.get('reason')}")
            max_signals_this_cycle = 0

        portfolio_gate_enabled = str(os.getenv("ENABLE_AI_PORTFOLIO_GATE", "false")).lower() in ("1", "true", "yes")
        ai_full_control = str(os.getenv("AI_FULL_CONTROL", "false")).lower() in ("1", "true", "yes")
        portfolio_window = max(1, int(os.getenv("AI_PORTFOLIO_WINDOW", "12") or 12))
        portfolio_batch_size = max(1, int(os.getenv("AI_PORTFOLIO_BATCH_SIZE", "4") or 4))

        # Every scanned coin gets one Final Score - the single source of truth every
        # module (Strategy, MarketRegime, CoinMemory, TradeSelector) only contributes
        # to. No metric here can reject a coin outright; a weak RR/volume/trust/
        # manipulation/memory reading just pulls the score down. This must run before
        # the portfolio gate below (2026-08-07 reorder) so select_signals_with_ai can
        # judge candidates by their FinalScore/component breakdown instead of raw
        # confidence - it used to run first and never saw a score at all.
        scored_coins = []
        for coin in coins:
            if is_symbol_order_blocked(coin["symbol"]):
                print(f"Пропущено: {coin['symbol']} (тимчасово заблоковано біржею для API-ордерів)")
                continue

            try:
                coin["memory_insights"] = get_symbol_insights(str(coin.get("symbol") or ""))
            except Exception as exc:
                print(f"Warning: failed to load memory insights for {coin.get('symbol')}: {exc}")
                coin["memory_insights"] = None

            core = _compute_final_score(coin, perf_stats)
            coin["final_score"] = core["score"]
            coin["score_components"] = core["components"]
            scored_coins.append(coin)

        scored_coins.sort(key=lambda c: float(c.get("final_score") or 0.0), reverse=True)

        _run_research_mode_cycle(scored_coins + wait_coins, tier1_threshold, tier2_threshold, tier3_threshold)
        _setup_disagreement_result = _run_setup_disagreement_cycle(scored_coins + wait_coins, client)
        setup_confluence_cache: Dict[str, Any] = (_setup_disagreement_result or {}).get("setups") or {}
        _run_btc_correlation_cycle(scored_coins + wait_coins, client)

        # Portfolio gate runs on the already-scored pool (top-N by FinalScore, before
        # tiering) so the AI can pick candidates on its own judgment even if they
        # wouldn't have cleared a tier on the numbers alone. A pick only guarantees
        # inclusion in the Tier 1 consultant-review pool (and an immediate demo mirror,
        # same as any other Tier 1 candidate) - the actual send still requires the
        # consultant-adjusted Final Score to clear tier1_threshold, same as everyone
        # else (single source of truth - no module gets to bypass that check).
        # AI_FULL_CONTROL only controls whether the portfolio gate's own score substitutes for a
        # second individual consultant call, not whether the threshold applies.
        selected_symbols = None
        portfolio_result = None
        portfolio_decisions: Dict[str, Any] = {}
        if portfolio_gate_enabled and scored_coins:
            gate_candidates = scored_coins[:portfolio_window]
            portfolio_result = select_signals_with_ai(
                gate_candidates,
                max_to_pick=min(max_signals_this_cycle, portfolio_batch_size),
            )
            if portfolio_result.get("enabled"):
                selected_symbols = set(portfolio_result.get("selected_symbols") or [])
                portfolio_decisions = portfolio_result.get("decisions") if isinstance(portfolio_result.get("decisions"), dict) else {}
                print(
                    "AI portfolio gate: "
                    f"provider={portfolio_result.get('provider')} model={portfolio_result.get('model')} "
                    f"picked={len(selected_symbols)}"
                )
                if portfolio_result.get("reason"):
                    print(f"AI portfolio reason: {portfolio_result.get('reason')}")
            else:
                print(f"AI portfolio gate disabled/fallback: {portfolio_result.get('reason')}")

        for coin in scored_coins:
            coin["ai_portfolio_pick"] = bool(selected_symbols) and coin["symbol"] in selected_symbols
            _log_final_score_breakdown(coin, {"score": coin["final_score"], "components": coin["score_components"]}, decision=None, reason=None)

        # Demo/training is decided entirely from the core Final Score, before any AI
        # call - AI must never deprive the system of learning data. Tier 1 candidates
        # get their demo mirror opened here too, unconditionally; the AI consultant
        # step below only ever decides the Telegram/real-eligible SEND, never reverses
        # a demo open that already happened.
        active_trades_snapshot = list_active_trades() or {}
        demo_opened_this_cycle = 0
        tier1_pool = []

        # 2026-08-21: autonomous real trading must open on the SAME bar demo
        # does - the user's own correction after 7 real-trade-free hours: the
        # validated demo profitability (91+ closed trades, PF ~1.5-1.7) comes
        # from BOTH tier1 (score>=85) AND tier2 (score>=65) signals combined,
        # not just the historically-conservative tier1-only Telegram-approval
        # bar. So real dispatch now fires inline, right alongside the demo
        # open, for both tiers - bypassing the AI-consult/entry-recheck
        # pipeline below entirely (that pipeline only ever gated the Telegram
        # SEND to a human, which no longer exists in autonomous mode; demo
        # itself never went through it either). tier1_pool stays populated
        # only when the flag is off, so the old manual-approval loop below
        # naturally becomes a no-op under autonomous mode - not deleted, just
        # never fed a candidate.
        def _maybe_dispatch_real(coin: Dict[str, Any]) -> None:
            nonlocal sent
            if not REAL_AUTONOMOUS_TRADING_ENABLED:
                return
            # 2026-08-23: weekend trading window (trading_calendar.py) - see
            # _maybe_open_demo below for the full rationale/evidence. Existing
            # positions are untouched, only new real opens pause.
            # 2026-08-29: paused via WEEKEND_TRADING_GATE_ENABLED=False - see
            # config.py's comment for why.
            if WEEKEND_TRADING_GATE_ENABLED and trading_calendar.is_weekend_trading_closed():
                return
            # 2026-08-27: manual-only pause - replaces the removed
            # MAX_CONSECUTIVE_BOT_LOSSES auto-block. Toggled solely via the
            # "Зупинити нові позиції (реал)" / "Відновити нові позиції (реал)"
            # Telegram buttons, no automatic trigger. Existing positions are
            # never touched, only new real opens.
            if real_trading_state.is_paused():
                return
            # 2026-08-22: found live - BREAKOUT regime is a confirmed net loser
            # (config.py's BREAKOUT_DEMO_GATE_ENABLED comment: -$57.40/18 trades
            # WR 27.8%, then -$143.51/20 trades WR ~25% across two independent
            # samples) and demo already diverts it away from the real demo book
            # via _demo_manager_for_coin - but this real dispatch had no such
            # gate, so BREAKOUT coins went straight to real money. Overnight:
            # 37 of 50 real opens (74%) were BREAKOUT, 9W/24L on the ones that
            # closed (~27% WR, matching the historical figure almost exactly) -
            # the main driver of the negative real P&L. Same kill-switch reused,
            # not a new one - once the regime is retrained/re-validated on the
            # demo side, this gate lifts automatically too.
            if BREAKOUT_DEMO_GATE_ENABLED and str(coin.get("market_regime") or "").upper() == "BREAKOUT":
                return
            # 2026-08-27: 632 real+demo closed trades cross-tabbed by (side,
            # BTC's own EMA-trend state at entry) found SHORT fired while BTC
            # was itself in a bull EMA stack was the worst segment in the
            # whole dataset (n=80, win rate 18.8%, -$153.68) - see
            # btc_trend_gate.py's module docstring for the full evidence and
            # why this is a different, cruder check than the per-symbol BTC
            # correlation btc_correlation_observer.py already found weak.
            # 2026-09-03: extended to also block SHORT during BTC SIDE (chop),
            # not just BULL - see short_blocked_unless_btc_bear's docstring.
            if BTC_TREND_GATE_ENABLED and btc_trend_gate.short_blocked_unless_btc_bear(client, coin.get("signal")):
                return
            # 2026-08-22: same gap as BREAKOUT above - config.py's SETUP_
            # DISAGREEMENT_GATE_ENABLED (498 live observations: the old core is
            # wrong 54-60% of the time when the Setup Engine independently reads
            # the opposite direction) was deliberately kept demo-only back when
            # real trading was still manual/Telegram-approved with a human as
            # the safety net - that reasoning no longer holds now that real
            # trading is fully autonomous. Mirrors demo_engine.open_demo_trade's
            # own construction of position_side/execution_entry_price exactly.
            if SETUP_DISAGREEMENT_GATE_ENABLED:
                signal = str(coin.get("signal") or "").upper()
                position_side = "LONG" if signal in ("LONG", "BUY") else "SHORT"
                try:
                    market_price = _extract_ticker_price(client.get_ticker(coin["symbol"]))
                except Exception:
                    market_price = None
                entry_for_check = float(market_price) if market_price else _safe_float(coin.get("entry"))
                if entry_for_check > 0 and demo_engine._setup_engine_disagrees(
                    coin["symbol"], client, position_side, entry_for_check, coin.get("atr"), coin.get("volume_ratio")
                ):
                    return
            if coin["symbol"] in active_trades_snapshot:
                return
            if max_signals_this_cycle <= 0 or sent >= max_signals_this_cycle:
                return
            _dispatch_autonomous_real_open(executor, coin, account_info, symbol_limits)
            sent += 1

        def _maybe_open_demo(coin: Dict[str, Any]) -> None:
            """2026-08-23: weekend trading window (trading_calendar.py) - the user's
            own read of the data: real losses since Saturday matched a weekend-
            specific performance drop confirmed in demo's own parameter-identical
            history over the same week (Wed/Thu/Fri win rate 54-69%, profitable;
            Sat/Sun 17-28%, net-negative - same code, same thresholds, only the
            calendar day differs). Only the PURE demo book pauses new opens here -
            a BREAKOUT-regime coin routed to breakout_shadow_manager (see
            _demo_manager_for_coin) keeps opening regardless, since that book's
            whole purpose is uninterrupted data collection for a future regime
            re-validation, same principle as Momentum's shadow pipeline."""
            nonlocal demo_opened_this_cycle
            manager_for_coin = _demo_manager_for_coin(coin)
            if manager_for_coin is None:
                # 2026-08-29: paused via WEEKEND_TRADING_GATE_ENABLED=False -
                # see config.py's comment for why.
                if WEEKEND_TRADING_GATE_ENABLED and trading_calendar.is_weekend_trading_closed():
                    return
                # 2026-08-27: manual-only pause, own flag from the real-side
                # one (demo_trade_manager.is_paused) so the two books can be
                # paused independently - "Зупинити нові позиції (демо)" /
                # "Відновити нові позиції (демо)" Telegram buttons.
                if demo_trade_manager.is_paused():
                    return
                # 2026-08-27: see the matching comment in _maybe_dispatch_real -
                # same gate, same evidence. Exempted for breakout_shadow_manager's
                # book (manager_for_coin is not None there) for the same reason
                # the weekend gate is: that book's whole purpose is uninterrupted
                # data collection, not filtered performance.
                if BTC_TREND_GATE_ENABLED and btc_trend_gate.short_blocked_unless_btc_bear(client, coin.get("signal")):
                    return
            try:
                # 2026-09-01: INVERT_DEMO_SIGNAL_ENABLED - see config.py. Scoped to
                # manager_for_coin is None (the primary demo book only) so breakout_
                # shadow_manager's unfiltered observation stays untouched.
                invert = INVERT_DEMO_SIGNAL_ENABLED and manager_for_coin is None
                if demo_engine.open_demo_trade(coin, symbol_limits, client, manager=manager_for_coin, invert_side=invert):
                    demo_opened_this_cycle += 1
            except Exception as exc:
                print(f"Demo trading warning: {exc}")

        for coin in scored_coins:
            score = float(coin.get("final_score") or 0.0)

            # 2026-08-28: replaces the final_score/tier-threshold dispatch decision
            # below - see CONFLUENCE_GATE_ENABLED in config.py for the evidence this
            # is based on. final_score is still computed/logged above (still feeds
            # risk_sizing leverage, coin_memory, HIGH_SCORE_*_BYPASS, etc.) but no
            # longer decides which signals become trades.
            if CONFLUENCE_GATE_ENABLED:
                # 2026-08-28 fix: a BREAKOUT-regime coin routed to breakout_shadow_
                # manager must stay exempt from the confluence gate too, same
                # principle already applied to the weekend/BTC-trend gates inside
                # _maybe_open_demo - that book's whole purpose is uninterrupted
                # observation. Checking this BEFORE the gate (not after) matters:
                # the gate must never even run for shadow-routed coins, or this
                # book silently stops observing whatever fails confluence.
                if _demo_manager_for_coin(coin) is not None:
                    _maybe_open_demo(coin)
                    _maybe_dispatch_real(coin)
                    continue
                confirming = _coin_passes_confluence_gate(coin, setup_confluence_cache, client)
                if confirming is None:
                    print(f"Навчання (no confluence match): {coin['symbol']} score={score:.2f} - {coin.get('signal')}")
                    # 2026-09-07: DEMO_CONFLUENCE_GATES_ENABLED observation window
                    # - see config.py's comment / project_confluence_gate_audit_
                    # 2026-09-07.md (offline replication at n=2413-6218 found the
                    # n=24 evidence behind this gate doesn't hold at scale). Real
                    # dispatch is NEVER reached here regardless of this flag -
                    # only demo re-observes what the gate would otherwise discard,
                    # tagged gate_bypass_reason so it can be analyzed separately
                    # from the gate-passing population once enough accumulates.
                    if not DEMO_CONFLUENCE_GATES_ENABLED:
                        coin["gate_bypass_reason"] = "confluence_gate_bypass"
                        if not (ENTRY_QUALITY_GATE_ENABLED and _coin_fails_entry_quality(coin)):
                            _maybe_open_demo(coin)
                    continue
                # 2026-09-02: see ENTRY_QUALITY_GATE_ENABLED in config.py - a
                # per-side quality check (LONG blocked only above a volatility
                # threshold, SHORT never blocked here), not a blanket direction
                # ban. Checked after the confluence gate (same position as every
                # other post-confluence filter) so it only trims an already-
                # qualified population, not double-counts.
                if ENTRY_QUALITY_GATE_ENABLED and _coin_fails_entry_quality(coin):
                    print(f"Навчання (entry quality - high-ATR LONG): {coin['symbol']} score={score:.2f} atr={coin.get('atr')}")
                    continue
                _maybe_open_demo(coin)
                _maybe_dispatch_real(coin)
                continue

            # Pre-2026-08-28 tier1/tier2/tier3 threshold branch - unchanged,
            # kept as the exact revert path when CONFLUENCE_GATE_ENABLED=False.
            ai_picked = bool(coin.get("ai_portfolio_pick"))

            if ai_picked or score >= tier1_threshold:
                _maybe_open_demo(coin)
                _maybe_dispatch_real(coin)
                if not REAL_AUTONOMOUS_TRADING_ENABLED:
                    tier1_pool.append(coin)
            elif score >= tier2_threshold:
                _maybe_open_demo(coin)
                _maybe_dispatch_real(coin)
            elif score >= tier3_threshold:
                print(f"Навчання (Tier3): {coin['symbol']} score={score:.2f} - {coin.get('signal')}")

        _capture_real_starting_deposit(account_info)
        _check_weekend_trading_transition()

        for coin in tier1_pool:
            if max_signals_this_cycle <= 0 or sent >= max_signals_this_cycle:
                continue

            if coin["symbol"] in active_trades_snapshot:
                print(f"Пропущено: {coin['symbol']} (вже є відкрита позиція)")
                continue

            if not should_send(coin["symbol"], coin["signal"], entry=coin.get("entry"), rr=coin.get("rr")):
                print(f"Пропущено: {coin['symbol']} (вже надсилалось)")
                continue

            ai_picked = bool(coin.get("ai_portfolio_pick"))
            recent_failure = _get_recent_open_failure(str(coin.get("symbol") or ""), str(coin.get("signal") or ""))
            if recent_failure:
                coin["last_open_failure"] = recent_failure
                coin["ai_mode"] = "REENTRY_REPAIR"

            if ai_picked and ai_full_control:
                # Trust the portfolio gate's own screening instead of spending a second
                # consultant call - still just a bounded delta, same as everywhere else.
                decision = portfolio_decisions.get(coin.get("symbol"), {}) if isinstance(portfolio_decisions, dict) else {}
                decision_score = _safe_float(decision.get("score"))
                if decision_score >= 85.0:
                    delta = 8.0
                elif decision_score >= 70.0:
                    delta = 5.0
                elif decision_score >= 55.0:
                    delta = 0.0
                elif decision_score >= 40.0:
                    delta = -5.0
                else:
                    delta = -10.0
                ai_review = {
                    "delta": delta,
                    "critical_veto": False,
                    "explanation": decision.get("reason") or (portfolio_result.get("reason") if isinstance(portfolio_result, dict) else "portfolio selected"),
                    "provider": "AI_PORTFOLIO_GATE",
                }
            else:
                ai_review = consult_final_score(
                    coin, {"score": coin.get("final_score"), "components": coin.get("score_components")}
                )
            coin["ai_review"] = ai_review

            if coin.get("ai_mode") == "REENTRY_REPAIR":
                retry_plan = ai_review.get("retry_plan")
                if retry_plan:
                    print(f"AI reentry plan for {coin['symbol']}: {retry_plan}")

            if ai_review.get("critical_veto"):
                if relax_send_mode:
                    print(
                        f"Telegram test relax bypass AI critical veto: {coin['symbol']} "
                        f"(reason={ai_review.get('explanation')})"
                    )
                else:
                    log_ai_rejection(coin, ai_review, stage="pre_send")
                    print(f"Пропущено: {coin['symbol']} (AI critical veto: {ai_review.get('explanation')})")
                    continue

            final = _compute_final_score(coin, perf_stats, ai_review=ai_review)
            coin["final_score"] = final["score"]
            coin["score_components"] = final["components"]
            final_score = final["score"]

            if final_score < tier1_threshold:
                # AI's consultant delta pulled it back below the send bar - the demo
                # trade already opened above and is never reversed by this (ТЗ §6).
                _log_final_score_breakdown(coin, final, decision="skip", reason=f"FinalScore {final_score:.2f} < {tier1_threshold:.2f} after AI consult")
                continue

            coin["account_info"] = account_info
            coin["risk_data"] = calculate_risk_metrics(
                balance=account_info.get("account_balance") or 0,
                entry_price=coin.get("entry"),
                stop_loss=coin.get("sl"),
                leverage=DEFAULT_LEVERAGE,
                risk_percent=RISK_PER_TRADE,
            )
            coin["leverage"] = normalize_leverage(
                coin["symbol"],
                coin["risk_data"].get("recommended_leverage"),
                symbol_limits,
            )

            live_market_price = None
            try:
                ticker_payload = executor.client.get_ticker(coin["symbol"])
                live_market_price = _extract_ticker_price(ticker_payload)
            except Exception:
                live_market_price = None

            entry_drift_ratio = _entry_zone_drift_ratio(coin, live_market_price)
            if entry_drift_ratio > MAX_ENTRY_OUT_OF_ZONE_PCT:
                entry_recheck = _allow_entry_after_ai_recheck(coin, live_market_price, entry_drift_ratio)
                coin["entry_recheck"] = entry_recheck
                if not entry_recheck.get("allow_entry"):
                    if relax_send_mode:
                        print(
                            f"Telegram test relax bypass entry-zone reject: {coin['symbol']} "
                            f"(drift {entry_recheck.get('drift_pct')}%, score {entry_recheck.get('score')})"
                        )
                    else:
                        recheck_review = {
                            "delta": 0.0,
                            "critical_veto": True,
                            "explanation": (
                                f"entry recheck reject: {entry_recheck.get('reason')} "
                                f"(score {entry_recheck.get('score')} < {entry_recheck.get('required_score')})"
                            ),
                            "provider": entry_recheck.get("source") or "ENTRY_RECHECK",
                        }
                        log_ai_rejection(coin, recheck_review, stage="entry_recheck")
                        print(
                            f"Пропущено: {coin['symbol']} (market out of entry zone, AI recheck reject: "
                            f"score {entry_recheck.get('score')} < {entry_recheck.get('required_score')})"
                        )
                        continue
                print(
                    f"AI recheck дозволив вхід: {coin['symbol']} "
                    f"(drift {entry_recheck.get('drift_pct')}%, score {entry_recheck.get('score')})"
                )

            _log_final_score_breakdown(coin, final, decision="tier1_send", reason=None)
            print(f"Відправляю: {coin['symbol']}")

            # Demo mirror already opened, unconditionally, in the core-score pass above -
            # not repeated here, only the real/Telegram send happens at this point.
            # 2026-08-21: this whole loop only ever receives candidates when
            # REAL_AUTONOMOUS_TRADING_ENABLED is False (tier1_pool is only
            # populated in that case, see the core-score pass above) - the
            # manual-approval flow below is exactly what it always was.
            ok = send_message(
                format_message(coin),
                reply_markup=make_inline_buttons(coin),
            )
            if ok:
                add_trade(coin)

            if ok:
                print("Telegram: OK")
            else:
                print("Telegram: ERROR")

            sent += 1

        print(f"Demo trading (simulated): {demo_opened_this_cycle} opened this scan")

        print(f"\nВідправлено: {sent}")
        print(f"\nНаступне сканування через {SCAN_INTERVAL // 60} хвилин...\n")

        update_offset = wait_with_callback_polling(
            SCAN_INTERVAL,
            executor,
            account_info,
            symbol_limits,
            update_offset,
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nBot stopped by user (Ctrl+C).")
