"""Background Learning Engine: continuously walks the tradeable-symbol universe in
small batches during main.py's idle wait window, accumulating per-coin behavior
telemetry locally (via coin_memory/market_profile) with zero AI calls. Only rarely
(once/day or after enough new observations) does it compile a compact report and
make ONE call to ai.review_learning_report() for strategic tuning recommendations,
which then get applied locally for all future scans.

Never imports trade_manager execution helpers (open_trade/close_trade/...) or
TradeExecutor - read-only market data in, local JSON state out. summarize_trade_log()
is the one read-only trade_manager call used, and only on the rare AI-review path,
to give the report real strategy-effectiveness numbers.
"""

import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import ai
import coin_memory
import demo_trade_manager
import trade_manager
from bingx import BingXAPIError
from coin_memory import KNOWN_INDICATORS, MEMORY_DIR
from config import (
    AI_REVIEW_INTERVAL_HOURS,
    AI_REVIEW_MAX_NOTABLE_COINS,
    AI_REVIEW_MAX_PROBLEM_COINS,
    AI_REVIEW_MIN_OBSERVATIONS,
    CANDLE_LIMIT,
    LEARNING_BATCH_SIZE,
    LEARNING_BATCH_TIME_BUDGET_SECONDS,
    LEARNING_SYMBOL_PAUSE_COOLDOWN_SECONDS,
    MIN_CANDLES,
    TIMEFRAME,
)

# BingX error code for "symbol is paused/invalid" - not a transient network
# hiccup, so it gets a cooldown instead of being retried every single pass.
_SYMBOL_PAUSED_ERROR_CODE = 109415
import market_regime
from market_profile import build_snapshot_metrics, fetch_symbol_snapshot
from scanner import get_tradeable_symbols


def _with_regime(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """Adds the same ema_trend/market_regime fields scanner.gather_coin_analysis
    computes for the live scan path - the learning engine calls build_snapshot_metrics
    directly rather than through scanner, so it needs this one extra step itself to
    keep coin_memory's last_market_regime current."""
    price = snapshot.get("price") or 0.0
    ema20 = snapshot.get("ema20") or 0.0
    ema50 = snapshot.get("ema50") or 0.0
    ema200 = snapshot.get("ema200") or 0.0
    if price > ema20 > ema50 > ema200:
        snapshot["ema_trend"] = "BULL"
    elif price < ema20 < ema50 < ema200:
        snapshot["ema_trend"] = "BEAR"
    else:
        snapshot["ema_trend"] = "SIDE"
    snapshot["market_regime"] = market_regime.classify_regime(snapshot)
    return snapshot

STATE_FILE = os.path.join(MEMORY_DIR, "_learning_state.json")


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _default_state() -> Dict[str, Any]:
    return {
        "cursor_index": 0,
        "universe_size_at_cursor": 0,
        "last_batch_at": None,
        "total_passes_completed": 0,
        # symbol -> unix timestamp until which it's skipped (exchange reported it
        # paused/invalid via BingX error 109415) - pruned lazily as entries expire.
        "paused_symbols": {},
        "ai_review": {
            # A never-reviewed bot should wait a full interval/observation-count before its
            # first automatic review, not fire one immediately on the very first batch -
            # treat "never reviewed" as "just reviewed now" for scheduling purposes.
            "last_review_at": _now_iso(),
            "observations_since_review": 0,
            "last_recommendations": {},
            "trust_score_snapshot": {},
            # 2026-08-25: a reversal not yet confirmed by a second consecutive
            # review - see _reconcile_atr_adjustment's docstring.
            "pending_atr_adjustment": None,
        },
    }


def _load_state() -> Dict[str, Any]:
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    merged = _default_state()
                    merged.update(data)
                    review_defaults = _default_state()["ai_review"]
                    if not isinstance(merged.get("ai_review"), dict):
                        merged["ai_review"] = review_defaults
                    else:
                        for key, default in review_defaults.items():
                            merged["ai_review"].setdefault(key, default)
                    return merged
        except Exception:
            pass
    return _default_state()


def _save_state(state: Dict[str, Any]) -> None:
    os.makedirs(MEMORY_DIR, exist_ok=True)
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


def _hours_since(iso_ts: Any) -> float:
    if not iso_ts:
        return float("inf")
    try:
        ts = datetime.fromisoformat(str(iso_ts).replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        delta = datetime.now(timezone.utc) - ts
        return delta.total_seconds() / 3600.0
    except Exception:
        return float("inf")


def _review_due(state: Dict[str, Any]) -> bool:
    review = state.get("ai_review", {})
    hours_elapsed = _hours_since(review.get("last_review_at"))
    observations = int(review.get("observations_since_review") or 0)
    return hours_elapsed >= AI_REVIEW_INTERVAL_HOURS or observations >= AI_REVIEW_MIN_OBSERVATIONS


def get_state() -> Dict[str, Any]:
    return _load_state()


def _prune_paused_symbols(paused: Dict[str, Any]) -> Dict[str, Any]:
    now_ts = time.time()
    return {symbol: until for symbol, until in paused.items() if float(until) > now_ts}


def _pause_symbol(state: Dict[str, Any], symbol: str) -> None:
    paused = state.setdefault("paused_symbols", {})
    paused[symbol] = time.time() + LEARNING_SYMBOL_PAUSE_COOLDOWN_SECONDS
    hours = max(int(LEARNING_SYMBOL_PAUSE_COOLDOWN_SECONDS // 3600), 1)
    print(f"Learning engine: {symbol} reported paused by exchange, skipping for ~{hours}h")


def run_learning_batch(
    client, batch_size: Optional[int] = None, time_budget_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """Sequential, self-throttled background pass over the tradeable-symbol universe.
    Called from main.py's wait_with_callback_polling - no new threads. Never touches
    trade_manager/TradeExecutor's order-placement or position-management helpers.

    batch_size/time_budget_seconds default to None (read the live LEARNING_BATCH_SIZE/
    LEARNING_BATCH_TIME_BUDGET_SECONDS module globals at call time, preserving the
    existing patch.object(le, "LEARNING_BATCH_SIZE", ...) test convention) - 2026-08-23:
    main.py now passes explicit larger values during the weekend trading-closed window
    (see trading_calendar.py) so idle capacity that would've gone toward evaluating new
    opens goes toward more/bigger learning passes instead."""
    effective_batch_size = LEARNING_BATCH_SIZE if batch_size is None else batch_size
    effective_time_budget = LEARNING_BATCH_TIME_BUDGET_SECONDS if time_budget_seconds is None else time_budget_seconds

    state = _load_state()

    try:
        symbols = get_tradeable_symbols(client)
    except Exception as exc:
        print(f"Learning engine: failed to list symbols: {exc}")
        return {"processed": 0, "error": str(exc)}

    if not symbols:
        return {"processed": 0}

    universe_size = len(symbols)
    start = state["cursor_index"] % universe_size
    deadline = time.time() + effective_time_budget

    paused_symbols = _prune_paused_symbols(state.get("paused_symbols") or {})

    snapshots: List[Dict[str, Any]] = []
    processed = 0
    idx = start

    for _ in range(min(effective_batch_size, universe_size)):
        if time.time() >= deadline:
            break
        symbol = symbols[idx % universe_size]
        if symbol in paused_symbols:
            idx += 1
            processed += 1
            continue
        try:
            df = fetch_symbol_snapshot(client, symbol, TIMEFRAME, CANDLE_LIMIT, MIN_CANDLES)
            if df is not None and len(df) > 0:
                snapshots.append(_with_regime({"symbol": symbol, **build_snapshot_metrics(df)}))
        except BingXAPIError as exc:
            if int(getattr(exc, "code", 0) or 0) == _SYMBOL_PAUSED_ERROR_CODE:
                _pause_symbol(state, symbol)
                paused_symbols = state["paused_symbols"]
            else:
                print(f"Learning engine: {symbol}: {exc}")
        except Exception as exc:
            print(f"Learning engine: {symbol}: {exc}")
        idx += 1
        processed += 1

    state["paused_symbols"] = _prune_paused_symbols(state.get("paused_symbols") or {})

    if snapshots:
        coin_memory.register_learning_batch(snapshots)

    new_cursor = (start + processed) % universe_size
    if processed >= universe_size or new_cursor < start:
        state["total_passes_completed"] = int(state.get("total_passes_completed") or 0) + 1
    state["cursor_index"] = new_cursor
    state["universe_size_at_cursor"] = universe_size
    state["last_batch_at"] = _now_iso()

    review = state.setdefault("ai_review", _default_state()["ai_review"])
    review["observations_since_review"] = int(review.get("observations_since_review") or 0) + processed

    _save_state(state)

    if processed and _review_due(state):
        _run_ai_review(state)

    return {"processed": processed, "snapshots": len(snapshots), "universe_size": universe_size}


def build_learning_report(state: Dict[str, Any]) -> Dict[str, Any]:
    """Compact aggregate report - scalars only, no raw history arrays - this is the
    token-cost lever that keeps the AI review cheap regardless of universe size."""
    review = state.get("ai_review", {})
    previous_snapshot = review.get("trust_score_snapshot")
    if not isinstance(previous_snapshot, dict):
        previous_snapshot = {}
    current_snapshot = coin_memory.get_trust_snapshot()

    ranked: List[Any] = []
    problem: List[Any] = []

    for symbol, trust_score in current_snapshot.items():
        profile = coin_memory.load_symbol_profile(symbol)
        learning_observations = int(profile.get("learning_observations") or 0)
        scan_observations = int(profile.get("scan_observations") or 0)
        if learning_observations < 1 and scan_observations < 1:
            continue

        delta = int(trust_score) - int(previous_snapshot.get(symbol, trust_score))
        breakout_count = int(profile.get("breakout_count") or 0)
        fake_breakout_count = int(profile.get("fake_breakout_count") or 0)
        fake_ratio = (fake_breakout_count / breakout_count) if breakout_count else 0.0
        sl_hit_rate = float(profile.get("sl_hit_rate") or 0.0)
        realized_events = int(profile.get("realized_events") or 0)

        entry = {
            "symbol": symbol,
            "trust_score": trust_score,
            "trust_score_delta": delta,
            "behavior_tags": profile.get("behavior_tags") or [],
            "win_rate": profile.get("win_rate"),
            "sl_hit_rate_pct": round(sl_hit_rate * 100.0, 1),
            # tp3_hit_rate/tp4_hit_rate are permanently frozen since the 2-TP +
            # trailing-runner redesign (no tp3/tp4 levels exist anymore) - tp2 is the
            # last real level.
            "tp2_hit_rate_pct": round(float(profile.get("tp2_hit_rate") or 0.0) * 100.0, 1),
            "breakout_count": breakout_count,
            "fake_breakout_count": fake_breakout_count,
            "retest_count": int(profile.get("retest_count") or 0),
            "avg_pullback_after_impulse_percent": profile.get("avg_pullback_after_impulse_percent"),
        }

        ranked.append((abs(delta) + fake_ratio * 20.0, entry))
        if sl_hit_rate >= 0.45 and realized_events >= 3:
            problem.append((sl_hit_rate, {**entry, "reason": f"sl_hit_rate {entry['sl_hit_rate_pct']}%"}))

    ranked.sort(key=lambda item: item[0], reverse=True)
    problem.sort(key=lambda item: item[0], reverse=True)

    try:
        demo_performance = demo_trade_manager.summarize_trade_log()
    except Exception as exc:
        demo_performance = {"error": str(exc)}

    global_stats = trade_manager.summarize_trade_log()

    # Surface each strategy's real vs. demo ("opened literally everything") track
    # record side by side, without Claude having to dig through global_stats'/
    # demo_performance's nested by_strategy blocks itself (ТЗ section 16-17: judge
    # each strategy on its own, recommend which to favor/de-emphasize).
    strategy_performance: Dict[str, Any] = {}
    for strategy_id, metrics in (global_stats.get("by_strategy") or {}).items():
        strategy_performance.setdefault(strategy_id, {})["real"] = metrics
    if isinstance(demo_performance, dict):
        for strategy_id, metrics in (demo_performance.get("by_strategy") or {}).items():
            strategy_performance.setdefault(strategy_id, {})["demo"] = metrics

    return {
        "period": {
            "since": review.get("last_review_at"),
            "until": _now_iso(),
            "observations": int(review.get("observations_since_review") or 0),
        },
        "global_stats": global_stats,
        # "What if I opened literally everything I sent" - a paper-traded baseline,
        # fully separate from the real (user-filtered) results above, so Claude can
        # tell whether the bot's own signal quality is actually good.
        "demo_performance": demo_performance,
        "strategy_performance": strategy_performance,
        "notable_coins": [entry for _, entry in ranked[:AI_REVIEW_MAX_NOTABLE_COINS]],
        "problem_coins": [entry for _, entry in problem[:AI_REVIEW_MAX_PROBLEM_COINS]],
        "known_indicator_tokens": list(KNOWN_INDICATORS),
    }


def _apply_recommendations(recommendations: Dict[str, Any]) -> None:
    per_symbol: Dict[str, Dict[str, Any]] = {}

    overrides = recommendations.get("behavior_overrides")
    if isinstance(overrides, dict):
        for symbol, override in overrides.items():
            if isinstance(override, dict):
                per_symbol.setdefault(str(symbol), {}).update(override)

    risky_symbols = recommendations.get("risky_symbols")
    if isinstance(risky_symbols, list):
        for symbol in risky_symbols:
            per_symbol.setdefault(str(symbol), {})["risky"] = True

    for symbol, recommendation in per_symbol.items():
        coin_memory.apply_ai_recommendation(symbol, recommendation)


def _direction(value: Any) -> int:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def _reconcile_atr_adjustment(review: Dict[str, Any], recommendations: Dict[str, Any]) -> Dict[str, Any]:
    """2026-08-25: found live - atr_multiplier_adjustment reversed direction
    between two consecutive reviews (+0.2 -> -0.1) within ~2 days on a small
    sample, undoing its own earlier widen-the-stops fix before it had any
    chance to show an effect. User's explicit ask: a single review must not
    flip this live-money-adjacent knob - a direction reversal only takes
    effect once a SECOND consecutive review agrees on the new direction;
    until then the previously-applied value keeps being used. Same-direction
    changes (including going from "no adjustment yet" to any direction) apply
    immediately, same as before - only reversals are held back. Only touches
    atr_multiplier_adjustment; every other recommendation field (risky_symbols,
    behavior_overrides, indicator/strategy_weight_adjustments) is unaffected."""
    new_value = recommendations.get("atr_multiplier_adjustment")
    if "atr_multiplier_adjustment" not in recommendations:
        return recommendations

    last_applied = review.get("last_recommendations") or {}
    current_value = last_applied.get("atr_multiplier_adjustment")
    new_dir = _direction(new_value)
    current_dir = _direction(current_value)

    is_reversal = new_dir != 0 and current_dir != 0 and new_dir != current_dir
    if not is_reversal:
        review["pending_atr_adjustment"] = None
        return recommendations

    pending_dir = _direction(review.get("pending_atr_adjustment"))
    if pending_dir == new_dir:
        # Second consecutive review agrees on the reversal - apply it.
        review["pending_atr_adjustment"] = None
        return recommendations

    # First time seeing this reversal - hold it, keep applying the old value.
    review["pending_atr_adjustment"] = new_value
    held = dict(recommendations)
    held["atr_multiplier_adjustment"] = current_value
    print(
        f"Learning engine: AI wants to reverse atr_multiplier_adjustment "
        f"({current_value} -> {new_value}) - holding until a second review agrees."
    )
    return held


def _run_ai_review(state: Dict[str, Any]) -> None:
    review = state.setdefault("ai_review", _default_state()["ai_review"])

    try:
        status = ai.get_ai_integration_status()
        if not status.get("ready"):
            print("Learning engine: AI review due but provider not ready, skipping")
            return
        report = build_learning_report(state)
        result = ai.review_learning_report(report)
    except Exception as exc:
        print(f"Learning engine: AI review failed: {exc}")
        return

    if result.get("applied"):
        recommendations = result.get("recommendations") or {}
        recommendations = _reconcile_atr_adjustment(review, recommendations)
        review["last_recommendations"] = recommendations
        _apply_recommendations(recommendations)
        print(f"Learning engine: AI strategic review applied ({result.get('provider')}/{result.get('model')})")
    else:
        print(f"Learning engine: AI review skipped - {result.get('reason')}")

    review["observations_since_review"] = 0
    review["last_review_at"] = _now_iso()
    review["trust_score_snapshot"] = coin_memory.get_trust_snapshot()
    _save_state(state)
