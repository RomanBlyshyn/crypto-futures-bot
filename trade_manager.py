import json
import os
import statistics
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from coin_memory import register_trade_log_entry
# 2026-08-22: reused directly rather than duplicated - these already model
# BingX's real USDT-M perpetuals taker fee/funding schedule (see their
# comments in config.py), demo just adopted them first. Found live: real
# trading's profit_usdt (-$2.08) never subtracted fees/funding at all while
# the actual account balance had dropped ~$7.18 from its starting deposit -
# close_trade/log_partial_close below now compute gross_profit separately and
# subtract a simulated exit_fee+funding_fee, exactly like demo_trade_manager.
from config import DEMO_TAKER_FEE_PCT, DEMO_FUNDING_RATE_PCT_PER_8H

ACTIVE_TRADES_FILE = "active_trades.json"
TRADE_LOG_FILE = "trade_log.json"
TRADE_STATS_FILE = "trade_stats.json"
DATA_QUALITY_ERROR_LOG_FILE = "trade_data_quality_errors.jsonl"


def _read_json(path: str, default: Any) -> Any:
    if not os.path.exists(path):
        return default

    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _write_json(path: str, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4, ensure_ascii=False)


def _now_iso() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def _default_trade_stats(tracking_since: Optional[str] = None) -> Dict[str, Any]:
    return {
        "tracking_since": tracking_since or _now_iso(),
        "last_event_at": None,
        "total_signals": 0,
        "total_opens": 0,
        "total_closes": 0,
        "total_skips": 0,
        "bot_opens": 0,
        "external_opens": 0,
        "profit": 0.0,
        "profit_percent": 0.0,
        "wins": 0,
        "losses": 0,
        "breakeven": 0,
        "win_rate": 0.0,
        "close_wins": 0,
        "close_losses": 0,
        "close_breakeven": 0,
        "close_win_rate": 0.0,
        "realized_events": 0,
        "average_profit": 0.0,
        "average_profit_percent": 0.0,
        "average_close_profit": 0.0,
        "average_close_profit_percent": 0.0,
        "average_duration_seconds": 0.0,
        "average_delay_seconds": 0.0,
        "total_duration_seconds": 0,
        "partial_closes": 0,
        "partial_profit": 0.0,
        "profit_usdt": 0.0,
        "partial_profit_usdt": 0.0,
        "average_profit_usdt": 0.0,
        "average_close_profit_usdt": 0.0,
        "total_fees_usdt": 0.0,
        "total_funding_usdt": 0.0,
        "bot_total_closes": 0,
        "bot_partial_closes": 0,
        "bot_realized_events": 0,
        "bot_wins": 0,
        "bot_losses": 0,
        "bot_breakeven": 0,
        "bot_win_rate": 0.0,
        "bot_realized_profit": 0.0,
        "bot_realized_profit_usdt": 0.0,
        "bot_realized_profit_percent": 0.0,
        "bot_average_profit_usdt": 0.0,
        "data_quality_issues_excluded": 0,
        # Per-TRADE (not per-fill) stats, scoped to the bot's own BOT_RECOMMENDED
        # trades - the numbers that answer "is the bot's own signal quality
        # actually profitable" without the event-level double counting above.
        # Mirrors demo_trade_manager.py's per-trade block; kept as a separate,
        # independent implementation rather than a shared import - real and demo
        # journals are deliberately isolated from each other everywhere else too.
        "bot_closed_trades": 0,
        "bot_trade_wins": 0,
        "bot_trade_losses": 0,
        "bot_trade_win_rate": 0.0,
        "bot_profit_factor": 0.0,
        "bot_expectancy_usdt": 0.0,
        "bot_average_rr": 0.0,
        "bot_max_drawdown_usdt": 0.0,
        "by_strategy": {},
    }


def _log_data_quality_error(kind: str, trade_id: str, symbol: str, details: Dict[str, Any]) -> None:
    """A close/partial-close with no valid entry_price can't produce a real
    profit figure - (exit-0)*qty is just the exit notional, not P&L. Instead of
    silently fabricating a number, flag it here (console + a standalone log) and
    the caller marks the log entry with data_quality_issue so summarize_trade_log
    excludes it from every real aggregate rather than corrupting them."""
    record = {"timestamp": _now_iso(), "kind": kind, "trade_id": trade_id, "symbol": symbol, "details": details}
    print(f"TRADE DATA QUALITY ERROR [{kind}] {symbol} ({trade_id}): {details}")
    try:
        with open(DATA_QUALITY_ERROR_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _make_trade_id(symbol: str) -> str:
    return f"{symbol}-{int(time.time() * 1000)}"


def _compute_fee(notional: float) -> float:
    return abs(notional) * (DEMO_TAKER_FEE_PCT / 100.0)


def _compute_funding(notional: float, held_since: Any, closed_at: Any) -> float:
    start = _parse_iso(held_since)
    end = _parse_iso(closed_at)
    if start is None or end is None:
        return 0.0
    held_hours = max((end - start).total_seconds() / 3600.0, 0.0)
    return abs(notional) * (DEMO_FUNDING_RATE_PCT_PER_8H / 100.0) * (held_hours / 8.0)


def calculate_risk_metrics(
    balance: Optional[float],
    entry_price: Optional[float],
    stop_loss: Optional[float],
    leverage: int = 1,
    risk_percent: float = 1.0,
) -> Dict[str, Any]:
    if not balance or not entry_price or not stop_loss:
        return {
            "recommended_leverage": leverage,
            "recommended_depo_percent": None,
            "position_size": None,
            "risk_amount": None,
        }

    balance = float(balance)
    entry_price = float(entry_price)
    stop_loss = float(stop_loss)
    risk_amount = balance * (risk_percent / 100)
    stop_distance = abs(entry_price - stop_loss)
    position_size = risk_amount / stop_distance if stop_distance else 0.0
    margin_used = position_size * entry_price / max(leverage, 1)
    recommended_depo_percent = round((margin_used / balance * 100) if balance else 0.0, 2)

    return {
        "recommended_leverage": leverage,
        "recommended_depo_percent": recommended_depo_percent,
        "position_size": round(position_size, 4),
        "risk_amount": round(risk_amount, 2),
        "margin_used": round(margin_used, 2),
    }


def load_active_trades() -> Dict[str, Any]:
    return _read_json(ACTIVE_TRADES_FILE, {})


def save_active_trades(trades: Dict[str, Any]) -> None:
    _write_json(ACTIVE_TRADES_FILE, trades)


def load_trade_log() -> List[Dict[str, Any]]:
    return _read_json(TRADE_LOG_FILE, [])


def save_trade_log(trade_log: List[Dict[str, Any]]) -> None:
    _write_json(TRADE_LOG_FILE, trade_log)


def add_active_trade(symbol: str, trade_data: Dict[str, Any]) -> None:
    trades = load_active_trades()
    trades[symbol] = trade_data
    save_active_trades(trades)


def remove_active_trade(symbol: str) -> None:
    trades = load_active_trades()
    if symbol in trades:
        del trades[symbol]
        save_active_trades(trades)


def get_active_trade(symbol: str) -> Optional[Dict[str, Any]]:
    return load_active_trades().get(symbol)


def append_trade_log(entry: Dict[str, Any]) -> None:
    trade_log = load_trade_log()
    trade_log.append(entry)
    save_trade_log(trade_log)
    try:
        register_trade_log_entry(entry)
    except Exception as exc:
        print(f"Warning: failed to update coin memory for event {entry.get('event')}: {exc}")
    summarize_trade_log()


def load_trade_stats() -> Dict[str, Any]:
    return _read_json(TRADE_STATS_FILE, {})


def save_trade_stats(stats: Dict[str, Any]) -> None:
    _write_json(TRADE_STATS_FILE, stats)


def reset_trade_tracking(tracking_since: Optional[str] = None) -> Dict[str, Any]:
    tracking_since = tracking_since or _now_iso()
    save_trade_log([])
    stats = _default_trade_stats(tracking_since)
    save_trade_stats(stats)
    return stats


def _make_position_id(position: Dict[str, Any]) -> str:
    return (
        str(position.get("positionId"))
        or str(position.get("orderId"))
        or f"{position.get('symbol')}:{position.get('side')}:{position.get('positionAmt') or position.get('size')}"
    )


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


def _parse_iso(value: Any) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(str(value).replace("Z", ""))
    except Exception:
        return None


def summarize_trade_log() -> Dict[str, Any]:
    trade_log = load_trade_log()
    saved_stats = load_trade_stats()
    tracking_since = saved_stats.get("tracking_since") if isinstance(saved_stats, dict) else None
    if not tracking_since and trade_log:
        tracking_since = trade_log[0].get("timestamp")

    summary = _default_trade_stats(tracking_since)
    trade_source_by_id: Dict[str, str] = {}
    by_trade: Dict[str, List[Dict[str, Any]]] = {}

    durations = []
    delays = []
    close_profit_sum = 0.0
    close_profit_percent_sum = 0.0
    realized_profit_percent_sum = 0.0
    total_invested = 0.0
    bot_total_invested = 0.0
    for entry in trade_log:
        event = entry.get("event")
        trade_id = str(entry.get("trade_id") or "")
        source = entry.get("source")
        if trade_id:
            by_trade.setdefault(trade_id, []).append(entry)
        if trade_id and event in ("open", "bot_open", "external_open"):
            if source:
                trade_source_by_id[trade_id] = str(source)
            elif event == "external_open":
                trade_source_by_id[trade_id] = "EXTERNAL"

        if entry.get("timestamp"):
            summary["last_event_at"] = entry.get("timestamp")
        if event == "signal":
            summary["total_signals"] += 1
        elif event in ("open", "bot_open"):
            summary["total_opens"] += 1
            summary["total_fees_usdt"] += _safe_float(entry.get("entry_fee"))
            if entry.get("source") == "BOT_RECOMMENDED":
                summary["bot_opens"] += 1
            elif entry.get("source") == "EXTERNAL":
                summary["external_opens"] += 1
        elif event == "external_open":
            summary["total_opens"] += 1
            summary["external_opens"] += 1
        elif event == "close":
            if entry.get("data_quality_issue"):
                # (exit-0)*qty from a lost/never-known entry_price isn't real P&L -
                # exclude entirely rather than let it corrupt every aggregate below.
                summary["data_quality_issues_excluded"] += 1
                continue
            summary["total_closes"] += 1
            profit = _safe_float(entry.get("profit"))
            profit_percent = _safe_float(entry.get("profit_percent"))
            invested = _safe_float(entry.get("entry_price")) * _safe_float(entry.get("quantity"))
            event_source = str(source or trade_source_by_id.get(trade_id) or "")
            is_bot_event = event_source == "BOT_RECOMMENDED"
            summary["profit"] += profit
            summary["total_fees_usdt"] += _safe_float(entry.get("exit_fee"))
            summary["total_funding_usdt"] += _safe_float(entry.get("funding_fee"))
            total_invested += invested
            close_profit_sum += profit
            close_profit_percent_sum += profit_percent
            realized_profit_percent_sum += profit_percent
            if is_bot_event:
                summary["bot_total_closes"] += 1
                summary["bot_realized_profit"] += profit
                bot_total_invested += invested
            if profit > 0:
                summary["wins"] += 1
                summary["close_wins"] += 1
                if is_bot_event:
                    summary["bot_wins"] += 1
            elif profit < 0:
                summary["losses"] += 1
                summary["close_losses"] += 1
                if is_bot_event:
                    summary["bot_losses"] += 1
            else:
                summary["breakeven"] += 1
                summary["close_breakeven"] += 1
                if is_bot_event:
                    summary["bot_breakeven"] += 1
            if entry.get("duration_seconds") is not None:
                durations.append(entry["duration_seconds"])
            if entry.get("signal_delay_seconds") is not None:
                delays.append(entry["signal_delay_seconds"])
        elif event == "partial_close":
            if entry.get("data_quality_issue"):
                summary["data_quality_issues_excluded"] += 1
                continue
            summary["partial_closes"] += 1
            profit = _safe_float(entry.get("profit"))
            profit_percent = _safe_float(entry.get("profit_percent"))
            invested = _safe_float(entry.get("entry_price")) * _safe_float(entry.get("quantity"))
            event_source = str(source or trade_source_by_id.get(trade_id) or "")
            is_bot_event = event_source == "BOT_RECOMMENDED"
            summary["partial_profit"] += profit
            summary["profit"] += profit
            summary["total_fees_usdt"] += _safe_float(entry.get("exit_fee"))
            summary["total_funding_usdt"] += _safe_float(entry.get("funding_fee"))
            total_invested += invested
            realized_profit_percent_sum += profit_percent
            if is_bot_event:
                summary["bot_partial_closes"] += 1
                summary["bot_realized_profit"] += profit
                bot_total_invested += invested
            if profit > 0:
                summary["wins"] += 1
                if is_bot_event:
                    summary["bot_wins"] += 1
            elif profit < 0:
                summary["losses"] += 1
                if is_bot_event:
                    summary["bot_losses"] += 1
            else:
                summary["breakeven"] += 1
                if is_bot_event:
                    summary["bot_breakeven"] += 1
        elif event == "skip":
            summary["total_skips"] += 1

    total_closes = summary["total_closes"]
    realized_events = int(total_closes + summary["partial_closes"])
    bot_realized_events = int(summary["bot_total_closes"] + summary["bot_partial_closes"])
    summary["realized_events"] = realized_events
    summary["bot_realized_events"] = bot_realized_events
    summary["win_rate"] = round((summary["wins"] / realized_events * 100.0), 2) if realized_events else 0.0
    summary["close_win_rate"] = round((summary["close_wins"] / total_closes * 100.0), 2) if total_closes else 0.0
    summary["bot_win_rate"] = round((summary["bot_wins"] / bot_realized_events * 100.0), 2) if bot_realized_events else 0.0

    # profit_percent is now a notional-weighted aggregate (sum($)/sum(invested)*100) -
    # mathematically coherent and always the same sign as the $ profit, unlike naively
    # summing each trade's own independent % (meaningless across differently-sized
    # positions, and the exact source of a real profit/negative-percent contradiction).
    summary["profit_percent"] = round(summary["profit"] / total_invested * 100.0, 4) if total_invested else 0.0
    summary["bot_realized_profit_percent"] = (
        round(summary["bot_realized_profit"] / bot_total_invested * 100.0, 4) if bot_total_invested else 0.0
    )

    summary["average_profit"] = round(summary["profit"] / realized_events, 6) if realized_events else 0.0
    summary["average_profit_percent"] = round(realized_profit_percent_sum / realized_events, 4) if realized_events else 0.0
    summary["average_close_profit"] = round(close_profit_sum / total_closes, 6) if total_closes else 0.0
    summary["average_close_profit_percent"] = round(close_profit_percent_sum / total_closes, 4) if total_closes else 0.0

    summary["profit_usdt"] = round(summary["profit"], 6)
    summary["partial_profit_usdt"] = round(summary["partial_profit"], 6)
    summary["total_fees_usdt"] = round(summary["total_fees_usdt"], 6)
    summary["total_funding_usdt"] = round(summary["total_funding_usdt"], 6)
    summary["average_profit_usdt"] = round(summary["average_profit"], 6)
    summary["average_close_profit_usdt"] = round(summary["average_close_profit"], 6)
    summary["bot_realized_profit_usdt"] = round(summary["bot_realized_profit"], 6)
    summary["bot_average_profit_usdt"] = round(summary["bot_realized_profit"] / bot_realized_events, 6) if bot_realized_events else 0.0

    summary["average_duration_seconds"] = round(sum(durations) / len(durations), 1) if durations else 0.0
    summary["average_delay_seconds"] = round(sum(delays) / len(delays), 1) if delays else 0.0
    summary["total_duration_seconds"] = int(sum(durations)) if durations else 0

    _summarize_bot_trades_by_strategy(by_trade, summary)

    save_trade_stats(summary)
    return summary


def _exit_bucket(reached_tp1: bool, close_reason: Optional[str]) -> str:
    """2026-08-21: ported from demo_trade_manager.py (same close-reason values
    apply here - main.manage_runner_exits produces the same trailing_stop_hit/
    momentum_exit_*/sl_hit reasons for real runners as demo_engine does for
    demo ones). Buckets a closed trade by how it actually ended."""
    reason = str(close_reason or "")
    if not reached_tp1:
        if reason == "timeout_exit":
            return "timeout_exit_before_tp1"
        return "full_stop_before_tp1"
    if reason == "trailing_stop_hit":
        return "tp1_then_trailing_stop"
    if reason.startswith("momentum_exit"):
        return "tp1_then_momentum_exit"
    if "sl_hit" in reason:
        return "tp1_then_sl_hit"
    return "tp1_then_other"


def _exit_reason_breakdown(trades: List[Dict[str, Any]]) -> Dict[str, int]:
    breakdown: Dict[str, int] = {}
    for t in trades:
        bucket = _exit_bucket(bool(t["reached"]["tp1"]), t.get("close_reason"))
        breakdown[bucket] = breakdown.get(bucket, 0) + 1
    return breakdown


def _runner_metrics(tp1_leg_trades: List[Dict[str, Any]], avg_tp1_leg_profit: float, avg_runner_leg_profit: float) -> Dict[str, Any]:
    """2026-08-21: ported verbatim from demo_trade_manager.py - see that
    module's docstring for why runner_win_rate is a binary profit>0/<0 split
    (SL moves to breakeven the instant TP1 fills, capping the runner's
    downside near zero, so a high rate mostly reflects that mechanism working,
    not predictive skill) and why runner_positive_close_rate is the same
    number under an honest name."""
    n = len(tp1_leg_trades)
    if n == 0:
        return {
            "runner_wins": 0, "runner_losses": 0, "runner_breakeven": 0, "runner_win_rate": 0.0,
            "runner_positive_close_rate": 0.0,
            "average_runner_duration_seconds": 0.0, "runner_giveback_pct_of_tp1": 0.0,
            "runner_median_profit_usdt": 0.0, "runner_total_profit_usdt": 0.0,
            "runner_trailing_exit_rate_pct": 0.0, "runner_momentum_exit_rate_pct": 0.0,
        }
    runner_wins = [t for t in tp1_leg_trades if t["runner_leg_profit"] > 0]
    runner_losses = [t for t in tp1_leg_trades if t["runner_leg_profit"] < 0]
    runner_be = [t for t in tp1_leg_trades if t["runner_leg_profit"] == 0]
    runner_durations = [t["runner_duration_seconds"] for t in tp1_leg_trades if t.get("runner_duration_seconds") is not None]
    runner_profits = [t["runner_leg_profit"] for t in tp1_leg_trades]
    trailing_exits = [t for t in tp1_leg_trades if t.get("close_reason") == "trailing_stop_hit"]
    momentum_exits = [t for t in tp1_leg_trades if str(t.get("close_reason") or "").startswith("momentum_exit")]
    win_rate = round(len(runner_wins) / n * 100.0, 2)
    return {
        "runner_wins": len(runner_wins),
        "runner_losses": len(runner_losses),
        "runner_breakeven": len(runner_be),
        "runner_win_rate": win_rate,
        "runner_positive_close_rate": win_rate,
        "average_runner_duration_seconds": round(sum(runner_durations) / len(runner_durations), 1) if runner_durations else 0.0,
        "runner_giveback_pct_of_tp1": (
            round(-avg_runner_leg_profit / avg_tp1_leg_profit * 100.0, 2)
            if avg_runner_leg_profit < 0 and avg_tp1_leg_profit > 0 else 0.0
        ),
        "runner_median_profit_usdt": round(statistics.median(runner_profits), 4),
        "runner_total_profit_usdt": round(sum(runner_profits), 4),
        "runner_trailing_exit_rate_pct": round(len(trailing_exits) / n * 100.0, 2),
        "runner_momentum_exit_rate_pct": round(len(momentum_exits) / n * 100.0, 2),
    }


def _metrics_for_trade_group(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Per-trade win rate/profit factor/expectancy/RR/max drawdown for one group
    of closed trades - used both for the overall bot-scoped summary and for each
    strategy's own subgroup (ТЗ section 16: judge each strategy on its own).

    2026-08-21: extended with the same per-leg (TP1 vs runner) breakdown
    demo_trade_manager.py already has, for real-trading stats parity - see
    REAL_AUTONOMOUS_TRADING_ENABLED in config.py. Requires each trade dict to
    also carry `reached`/`tp1_leg_profit`/`runner_leg_profit`/`close_reason`/
    `runner_duration_seconds` (see _summarize_bot_trades_by_strategy below)."""
    n = len(trades)
    if n == 0:
        return {"closed_trades": 0}

    wins = [t for t in trades if t["net_profit"] > 0]
    losses = [t for t in trades if t["net_profit"] < 0]

    gross_win = sum(t["net_profit"] for t in wins)
    gross_loss = sum(t["net_profit"] for t in losses)
    profit_factor = round(gross_win / abs(gross_loss), 4) if gross_loss else (round(gross_win, 4) if gross_win else 0.0)

    rr_values = [t["net_profit"] / t["planned_risk"] for t in trades if t["planned_risk"] > 0]
    average_rr = round(sum(rr_values) / len(rr_values), 4) if rr_values else 0.0

    tp1_leg_trades = [t for t in trades if t["reached"]["tp1"]]
    full_stop_trades = [t for t in trades if not t["reached"]["tp1"]]
    tp1_leg_rr_values = [t["tp1_leg_profit"] / t["planned_risk"] for t in tp1_leg_trades if t["planned_risk"] > 0]
    runner_leg_rr_values = [t["runner_leg_profit"] / t["planned_risk"] for t in tp1_leg_trades if t["planned_risk"] > 0]
    full_stop_rr_values = [t["runner_leg_profit"] / t["planned_risk"] for t in full_stop_trades if t["planned_risk"] > 0]

    ordered = sorted(trades, key=lambda t: t["closed_at"] or "")
    running = 0.0
    peak = 0.0
    max_dd = 0.0
    for t in ordered:
        running += t["net_profit"]
        if running > peak:
            peak = running
        max_dd = max(max_dd, peak - running)

    avg_tp1_leg_profit = round(sum(t["tp1_leg_profit"] for t in tp1_leg_trades) / len(tp1_leg_trades), 4) if tp1_leg_trades else 0.0
    avg_runner_leg_profit = round(sum(t["runner_leg_profit"] for t in tp1_leg_trades) / len(tp1_leg_trades), 4) if tp1_leg_trades else 0.0

    result = {
        "closed_trades": n,
        "trade_wins": len(wins),
        "trade_losses": len(losses),
        "trade_win_rate": round(len(wins) / n * 100.0, 2),
        "profit_factor": profit_factor,
        "expectancy_usdt": round(sum(t["net_profit"] for t in trades) / n, 4),
        "average_rr": average_rr,
        "average_rr_tp1_leg": round(sum(tp1_leg_rr_values) / len(tp1_leg_rr_values), 4) if tp1_leg_rr_values else 0.0,
        "average_rr_runner_leg": round(sum(runner_leg_rr_values) / len(runner_leg_rr_values), 4) if runner_leg_rr_values else 0.0,
        "average_rr_full_stop": round(sum(full_stop_rr_values) / len(full_stop_rr_values), 4) if full_stop_rr_values else 0.0,
        "trades_reached_tp1": len(tp1_leg_trades),
        "trades_full_stop_before_tp1": len(full_stop_trades),
        "avg_tp1_leg_profit_usdt": avg_tp1_leg_profit,
        "avg_runner_leg_profit_usdt": avg_runner_leg_profit,
        "exit_reason_breakdown": _exit_reason_breakdown(trades),
        "max_drawdown_usdt": round(max_dd, 4),
    }
    result.update(_runner_metrics(tp1_leg_trades, avg_tp1_leg_profit, avg_runner_leg_profit))
    return result


def _summarize_bot_trades_by_strategy(by_trade: Dict[str, List[Dict[str, Any]]], summary: Dict[str, Any]) -> None:
    """Per-trade (not per-fill) stats scoped to the bot's own BOT_RECOMMENDED
    trades, plus a by_strategy breakdown - which strategy is actually earning its
    keep, judged on real trades rather than the event-level aggregates above."""
    bot_trades = []
    for trade_id, events in by_trade.items():
        open_event = next((e for e in events if e.get("event") in ("open", "bot_open")), None)
        if open_event is None or open_event.get("source") != "BOT_RECOMMENDED":
            continue

        close_event = next((e for e in events if e.get("event") == "close" and not e.get("data_quality_issue")), None)
        if close_event is None:
            continue

        net_profit = sum(
            _safe_float(e.get("profit"))
            for e in events
            if e.get("event") in ("close", "partial_close") and not e.get("data_quality_issue")
        )
        entry_price = _safe_float(open_event.get("entry_price"))
        stop_loss = open_event.get("stop_loss")
        quantity = _safe_float(open_event.get("quantity"))
        planned_risk = abs(entry_price - _safe_float(stop_loss)) * quantity if stop_loss else 0.0

        # 2026-08-21: per-leg split for real-trading stats parity with
        # demo_trade_manager.py - see reconcile_trade_journal's comment on why
        # "tp1_hit" is the only partial-close reason a real trade ever gets
        # under the current TP structure.
        reached = {tp: any(e.get("reason") == f"{tp}_hit" for e in events) for tp in ("tp1", "tp2")}
        tp1_event = next((e for e in events if e.get("reason") == "tp1_hit"), None)
        tp1_leg_profit = sum(
            _safe_float(e.get("profit"))
            for e in events
            if e.get("event") == "partial_close" and e.get("reason") == "tp1_hit" and not e.get("data_quality_issue")
        )
        runner_leg_profit = _safe_float(close_event.get("profit"))

        bot_trades.append({
            "trade_id": trade_id,
            "strategy": (open_event.get("meta") or {}).get("strategy") or "unknown",
            "net_profit": net_profit,
            "planned_risk": planned_risk,
            "closed_at": close_event.get("timestamp"),
            "reached": reached,
            "tp1_leg_profit": tp1_leg_profit,
            "runner_leg_profit": runner_leg_profit,
            "close_reason": close_event.get("reason"),
            "runner_duration_seconds": (
                (_parse_iso(close_event.get("timestamp")) - _parse_iso(tp1_event.get("timestamp"))).total_seconds()
                if tp1_event and _parse_iso(close_event.get("timestamp")) and _parse_iso(tp1_event.get("timestamp"))
                else None
            ),
        })

    overall = _metrics_for_trade_group(bot_trades)
    summary["bot_closed_trades"] = overall.get("closed_trades", 0)
    summary["bot_trade_wins"] = overall.get("trade_wins", 0)
    summary["bot_trade_losses"] = overall.get("trade_losses", 0)
    summary["bot_trade_win_rate"] = overall.get("trade_win_rate", 0.0)
    summary["bot_profit_factor"] = overall.get("profit_factor", 0.0)
    summary["bot_expectancy_usdt"] = overall.get("expectancy_usdt", 0.0)
    summary["bot_average_rr"] = overall.get("average_rr", 0.0)
    summary["bot_max_drawdown_usdt"] = overall.get("max_drawdown_usdt", 0.0)
    # 2026-08-21: per-leg/runner stats parity with demo_trade_manager.py - bot_
    # prefixed to match this summary's existing convention (mixes bot+external
    # event-level aggregates above, but these per-trade breakdowns only ever
    # make sense scoped to the bot's own BOT_RECOMMENDED trades).
    for key in (
        "average_rr_tp1_leg", "average_rr_runner_leg", "average_rr_full_stop",
        "trades_reached_tp1", "trades_full_stop_before_tp1",
        "avg_tp1_leg_profit_usdt", "avg_runner_leg_profit_usdt", "exit_reason_breakdown",
        "runner_wins", "runner_losses", "runner_breakeven", "runner_win_rate",
        "runner_positive_close_rate", "average_runner_duration_seconds",
        "runner_giveback_pct_of_tp1", "runner_median_profit_usdt", "runner_total_profit_usdt",
        "runner_trailing_exit_rate_pct", "runner_momentum_exit_rate_pct",
    ):
        summary[f"bot_{key}"] = overall.get(key, 0.0 if key != "exit_reason_breakdown" else {})

    by_strategy: Dict[str, Any] = {}
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for t in bot_trades:
        groups.setdefault(t["strategy"], []).append(t)
    for strategy_id, trades in groups.items():
        by_strategy[strategy_id] = _metrics_for_trade_group(trades)
    summary["by_strategy"] = by_strategy


def sync_positions(positions: Any, account_info: Dict[str, Any]) -> None:
    if positions is None:
        return

    if isinstance(positions, dict):
        positions = positions.get("positions") or positions.get("data") or []

    if not isinstance(positions, list):
        return

    existing_trade_ids = {
        entry.get("trade_id")
        for entry in load_trade_log()
        if entry.get("event") in ("open", "external_open")
    }
    active_trades = load_active_trades()
    existing_trade_ids.update(
        trade.get("trade_id")
        for trade in active_trades.values()
        if isinstance(trade, dict) and trade.get("trade_id")
    )
    # Our own bot-opened trades use a synthetic trade_id ("SYMBOL-timestamp"), which never
    # matches the exchange's real positionId used by _make_position_id below - so id-matching
    # alone can never recognize a bot-opened position as already tracked. Match by symbol too,
    # or every bot-opened position eventually gets silently reclassified as EXTERNAL (losing its
    # real SL/TP and BOT_RECOMMENDED tag) the first time sync_positions runs after it opens.
    existing_symbols = {
        trade.get("symbol")
        for trade in active_trades.values()
        if isinstance(trade, dict) and trade.get("symbol")
    }

    for position in positions:
        symbol = position.get("symbol")
        if symbol in existing_symbols:
            continue

        trade_id = _make_position_id(position)
        if trade_id in existing_trade_ids:
            continue
        side = (
            position.get("positionSide")
            or position.get("side")
            or ("LONG" if _safe_float(position.get("positionAmt")) > 0 else "SHORT")
        )
        quantity = abs(_safe_float(position.get("positionAmt") or position.get("size") or 0))
        entry_price = _safe_float(position.get("entryPrice") or position.get("avgEntryPrice") or position.get("openPrice") or position.get("price"))
        stop_loss = _safe_float(position.get("stopLoss") or position.get("sl")) or None
        take_profits = {
            "tp1": _safe_float(position.get("tp1")) or None,
            "tp2": _safe_float(position.get("tp2")) or None,
            "tp3": _safe_float(position.get("tp3")) or None,
            "tp4": _safe_float(position.get("tp4")) or None,
        }

        entry = {
            "id": str(uuid.uuid4()),
            "event": "external_open",
            "timestamp": _now_iso(),
            "trade_id": trade_id,
            "symbol": symbol,
            "side": side,
            "entry_price": entry_price,
            "quantity": quantity,
            "stop_loss": stop_loss,
            "take_profits": take_profits,
            "leverage": position.get("leverage"),
            "position_mode": position.get("positionMode") or position.get("position_mode"),
            "status": "OPEN",
            "source": "EXTERNAL",
            "market_info": position,
            "account_info": account_info or {},
        }
        append_trade_log(entry)
        add_active_trade(symbol, {
            "trade_id": trade_id,
            "symbol": symbol,
            "side": side,
            "entry_price": entry_price,
            "quantity": quantity,
            "stop_loss": stop_loss,
            "take_profits": take_profits,
            "leverage": position.get("leverage"),
            "position_mode": position.get("positionMode") or position.get("position_mode"),
            "status": "OPEN",
            "opened_at": _now_iso(),
            "market_info": position,
            "account_info": account_info or {},
            "risk_data": {},
            "meta": {"source": "EXTERNAL"},
        })


def log_skip(signal_token: str, coin: Dict[str, Any]) -> Dict[str, Any]:
    entry = {
        "id": str(uuid.uuid4()),
        "event": "skip",
        "timestamp": _now_iso(),
        "symbol": coin.get("symbol"),
        "signal": coin.get("signal"),
        "signal_token": signal_token,
        "confidence": coin.get("confidence"),
        "source": "BOT_SIGNAL",
        "status": "SKIPPED",
    }
    append_trade_log(entry)
    return entry


def open_trade(
    symbol: str,
    side: str,
    entry_price: float,
    quantity: float,
    stop_loss: Optional[float] = None,
    take_profits: Optional[Dict[str, Any]] = None,
    leverage: Optional[int] = None,
    position_mode: str = "oneway",
    order_id: Optional[str] = None,
    trade_id: Optional[str] = None,
    market_info: Optional[Dict[str, Any]] = None,
    account_info: Optional[Dict[str, Any]] = None,
    risk_data: Optional[Dict[str, Any]] = None,
    meta: Optional[Dict[str, Any]] = None,
    signal_timestamp: Optional[str] = None,
    signal_entry_price: Optional[float] = None,
) -> Dict[str, Any]:
    trade_id = trade_id or _make_trade_id(symbol)
    now = _now_iso()
    notional = float(entry_price) * float(quantity)
    entry_fee = _compute_fee(notional)
    active_trade = {
        "trade_id": trade_id,
        "symbol": symbol,
        "side": side,
        "entry_price": float(entry_price),
        "quantity": float(quantity),
        "stop_loss": stop_loss,
        "take_profits": take_profits or {},
        "leverage": leverage,
        "position_mode": position_mode,
        "order_id": order_id,
        "status": "OPEN",
        "opened_at": now,
        "market_info": market_info or {},
        "account_info": account_info or {},
        "risk_data": risk_data or {},
        "meta": meta or {},
        "signal_timestamp": signal_timestamp,
        "signal_entry_price": signal_entry_price,
        "entry_fee": entry_fee,
        "last_funding_at": now,
    }
    add_active_trade(symbol, active_trade)

    source = (meta or {}).get("source", "BOT_RECOMMENDED")
    active_trade["source"] = source

    entry = {
        "id": str(uuid.uuid4()),
        "event": "open",
        "trade_id": trade_id,
        "timestamp": now,
        "symbol": symbol,
        "side": side,
        "entry_price": float(entry_price),
        "quantity": float(quantity),
        "stop_loss": stop_loss,
        "take_profits": take_profits or {},
        "leverage": leverage,
        "position_mode": position_mode,
        "order_id": order_id,
        "status": "OPEN",
        "market_info": market_info or {},
        "account_info": account_info or {},
        "risk_data": risk_data or {},
        "meta": meta or {},
        "signal_timestamp": signal_timestamp,
        "signal_entry_price": signal_entry_price,
        "source": source,
        "entry_fee": entry_fee,
    }
    append_trade_log(entry)
    return active_trade


def list_active_trades() -> Dict[str, Any]:
    return load_active_trades()


def log_signal(coin: Dict[str, Any], source: Optional[str] = None) -> Dict[str, Any]:
    account_data = coin.get("account_info", {}) or {}
    risk_data = coin.get("risk_data", {}) or {}
    entry = {
        "id": str(uuid.uuid4()),
        "event": "signal",
        "timestamp": _now_iso(),
        "symbol": coin.get("symbol"),
        "signal": coin.get("signal"),
        "confidence": coin.get("confidence"),
        "entry_price": coin.get("entry"),
        "stop_loss": coin.get("sl"),
        "take_profits": {
            "tp1": coin.get("tp1"),
            "tp2": coin.get("tp2"),
            "tp3": coin.get("tp3"),
            "tp4": coin.get("tp4"),
        },
        "rr": coin.get("rr"),
        "reason": coin.get("reason"),
        "volume": coin.get("volume"),
        "vol_ma20": coin.get("vol_ma20"),
        "volume_ratio": coin.get("volume_ratio"),
        "volatility": coin.get("volatility"),
        "open_interest": coin.get("open_interest"),
        "manipulation_risk": coin.get("manipulation_risk"),
        "body_to_range": coin.get("body_to_range"),
        "wick_to_range": coin.get("wick_to_range"),
        "jump_percent": coin.get("jump_percent"),
        "ai_review": coin.get("ai_review"),
        "open_trades_count": account_data.get("open_trades_count"),
        "free_margin": account_data.get("free_margin"),
        "account_balance": account_data.get("account_balance"),
        "cross_margin": account_data.get("cross_margin"),
        "recommended_leverage": risk_data.get("recommended_leverage"),
        "recommended_depo_percent": risk_data.get("recommended_depo_percent"),
        "source": source,
        "status": "SIGNAL",
    }
    append_trade_log(entry)
    return entry


def close_trade(
    symbol: str,
    exit_price: float,
    quantity: Optional[float] = None,
    reason: Optional[str] = None,
    closed_at: Optional[str] = None,
    close_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    active_trade = get_active_trade(symbol)
    if active_trade is None:
        raise KeyError(f"No active trade found for symbol: {symbol}")

    quantity = float(quantity or active_trade.get("quantity", 0))
    entry_price = float(active_trade["entry_price"])
    side = active_trade["side"]
    closed_at = closed_at or _now_iso()

    if side == "LONG":
        gross_profit = (float(exit_price) - entry_price) * quantity
    else:
        gross_profit = (entry_price - float(exit_price)) * quantity

    exit_notional = float(exit_price) * quantity
    exit_fee = _compute_fee(exit_notional)
    funding_fee = _compute_funding(exit_notional, active_trade.get("last_funding_at") or active_trade.get("opened_at"), closed_at)
    profit = gross_profit - exit_fee - funding_fee

    invested = entry_price * quantity
    profit_percent = (gross_profit / invested * 100) if invested else 0.0

    data_quality_issue = None
    if entry_price <= 0:
        data_quality_issue = "invalid_entry_price"
        _log_data_quality_error(
            data_quality_issue, active_trade.get("trade_id") or "", symbol,
            {"entry_price": entry_price, "exit_price": exit_price, "quantity": quantity, "computed_profit": profit},
        )

    duration_seconds = None
    signal_delay_seconds = None

    try:
        opened_at = datetime.fromisoformat(active_trade["opened_at"].replace("Z", ""))
        closed_dt = datetime.fromisoformat(closed_at.replace("Z", ""))
        duration_seconds = int((closed_dt - opened_at).total_seconds())
        if active_trade.get("signal_timestamp"):
            signal_dt = datetime.fromisoformat(active_trade["signal_timestamp"].replace("Z", ""))
            signal_delay_seconds = int((opened_at - signal_dt).total_seconds())
    except Exception:
        duration_seconds = None
        signal_delay_seconds = None

    price_deviation_percent = None
    if active_trade.get("signal_entry_price"):
        try:
            signal_price = float(active_trade["signal_entry_price"])
            price_deviation_percent = round((entry_price - signal_price) / signal_price * 100, 2) if signal_price else None
        except Exception:
            price_deviation_percent = None

    entry = {
        "id": str(uuid.uuid4()),
        "event": "close",
        "trade_id": active_trade["trade_id"],
        "timestamp": closed_at,
        "symbol": symbol,
        "side": side,
        "entry_price": entry_price,
        "exit_price": float(exit_price),
        "quantity": quantity,
        "stop_loss": active_trade.get("stop_loss"),
        "take_profits": active_trade.get("take_profits"),
        "leverage": active_trade.get("leverage"),
        "position_mode": active_trade.get("position_mode"),
        "order_id": active_trade.get("order_id"),
        "gross_profit": gross_profit,
        "exit_fee": exit_fee,
        "funding_fee": funding_fee,
        "profit": profit,
        "profit_percent": profit_percent,
        "duration_seconds": duration_seconds,
        "signal_delay_seconds": signal_delay_seconds,
        "price_deviation_percent": price_deviation_percent,
        "reason": reason,
        "status": "CLOSED",
        "meta": close_meta or {},
        "source": (active_trade.get("meta") or {}).get("source") or active_trade.get("source"),
        "data_quality_issue": data_quality_issue,
    }
    append_trade_log(entry)
    remove_active_trade(symbol)
    return entry


def log_partial_close(
    symbol: str,
    exit_price: float,
    quantity: float,
    reason: Optional[str] = None,
    closed_at: Optional[str] = None,
    close_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    active_trade = get_active_trade(symbol)
    if active_trade is None:
        raise KeyError(f"No active trade found for symbol: {symbol}")

    initial_qty = float(active_trade.get("quantity", 0.0))
    quantity = float(quantity or 0.0)
    if quantity <= 0:
        raise ValueError("Partial close quantity must be positive")

    quantity = min(quantity, initial_qty)
    entry_price = float(active_trade["entry_price"])
    side = active_trade["side"]
    closed_at = closed_at or _now_iso()

    if side == "LONG":
        gross_profit = (float(exit_price) - entry_price) * quantity
    else:
        gross_profit = (entry_price - float(exit_price)) * quantity

    exit_notional = float(exit_price) * quantity
    exit_fee = _compute_fee(exit_notional)
    funding_fee = _compute_funding(exit_notional, active_trade.get("last_funding_at") or active_trade.get("opened_at"), closed_at)
    profit = gross_profit - exit_fee - funding_fee

    invested = entry_price * quantity
    profit_percent = (gross_profit / invested * 100) if invested else 0.0

    data_quality_issue = None
    if entry_price <= 0:
        data_quality_issue = "invalid_entry_price"
        _log_data_quality_error(
            data_quality_issue, active_trade.get("trade_id") or "", symbol,
            {"entry_price": entry_price, "exit_price": exit_price, "quantity": quantity, "computed_profit": profit},
        )

    entry = {
        "id": str(uuid.uuid4()),
        "event": "partial_close",
        "trade_id": active_trade["trade_id"],
        "timestamp": closed_at,
        "symbol": symbol,
        "side": side,
        "entry_price": entry_price,
        "exit_price": float(exit_price),
        "quantity": quantity,
        "gross_profit": gross_profit,
        "exit_fee": exit_fee,
        "funding_fee": funding_fee,
        "profit": profit,
        "profit_percent": profit_percent,
        "reason": reason,
        "status": "PARTIAL_CLOSED",
        "meta": close_meta or {},
        "source": (active_trade.get("meta") or {}).get("source") or active_trade.get("source"),
        "data_quality_issue": data_quality_issue,
    }
    append_trade_log(entry)

    remaining_qty = max(initial_qty - quantity, 0.0)
    active_trade["quantity"] = remaining_qty
    active_trade["last_funding_at"] = closed_at
    add_active_trade(symbol, active_trade)
    return entry


def update_trade(symbol: str, updates: Dict[str, Any]) -> Dict[str, Any]:
    active_trade = get_active_trade(symbol)
    if active_trade is None:
        raise KeyError(f"No active trade found for symbol: {symbol}")

    active_trade.update(updates)
    add_active_trade(symbol, active_trade)
    return active_trade


def add_trade(coin: Dict[str, Any]) -> Dict[str, Any]:
    return log_signal(coin)


def remove_trade(symbol: str) -> None:
    remove_active_trade(symbol)
