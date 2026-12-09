"""Journal for the bot's local paper-trading simulation of every signal sent to
Telegram - a near-clone of trade_manager.py pointed at its own files. Deliberately
does NOT call coin_memory.register_trade_log_entry anywhere: these results must
never affect the real trust scores/behavior tags used for live trading decisions -
the user explicitly asked for these to be fully separate "what if I opened
everything" statistics, not blended into real decision-making.

BingX doesn't offer a separate demo-trading API/account, so there is no second
exchange account here - positions are purely virtual, tracked locally against real
market prices (read via the bot's existing, already-authenticated client), never
placed as real orders anywhere.

2026-08-06 audit: added fee/funding modeling, a consolidated per-trade journal
(one row per trade with every TP/SL/breakeven timestamp), per-TRADE (not
per-event) statistics, and automatic math self-verification after every close -
see demo_verification_errors.jsonl for any invariant violation ever caught.
"""

import json
import os
import statistics
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from trade_manager import _make_trade_id
from config import DEMO_TAKER_FEE_PCT, DEMO_FUNDING_RATE_PCT_PER_8H, DEMO_STARTING_BALANCE_USD

DEMO_ACTIVE_TRADES_FILE = "demo_active_trades.json"
DEMO_TRADE_LOG_FILE = "demo_trade_log.json"
DEMO_TRADE_STATS_FILE = "demo_trade_stats.json"
DEMO_STATE_FILE = "demo_state.json"
DEMO_TRADE_JOURNAL_FILE = "demo_trade_journal.json"
DEMO_VERIFICATION_ERROR_LOG_FILE = "demo_verification_errors.jsonl"

_EPSILON = 1e-6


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


def _default_trade_stats(tracking_since: Optional[str] = None) -> Dict[str, Any]:
    return {
        "tracking_since": tracking_since or _now_iso(),
        "last_event_at": None,
        "total_opens": 0,
        "total_closes": 0,
        "profit": 0.0,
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
        "average_duration_seconds": 0.0,
        "total_duration_seconds": 0,
        "partial_closes": 0,
        "partial_profit": 0.0,
        "profit_usdt": 0.0,
        "average_profit_usdt": 0.0,
        # Per-TRADE stats (one data point per trade_id, not per fill) - these are the
        # numbers that answer "is the bot's own signal quality actually profitable",
        # unlike the event-level fields above which double-count partial TP fills.
        "closed_trades": 0,
        "trade_win_rate": 0.0,
        "trade_wins": 0,
        "trade_losses": 0,
        "trade_breakeven": 0,
        "profit_factor": 0.0,
        "expectancy_usdt": 0.0,
        "average_rr": 0.0,
        # RR broken down by leg (2026-08-07, see _summarize_per_trade) - diagnoses
        # whether a low blended average_rr comes from the fixed TP1 leg, the
        # dynamically-managed runner leg, or trades stopped out before TP1.
        "average_rr_tp1_leg": 0.0,
        "average_rr_runner_leg": 0.0,
        "average_rr_full_stop": 0.0,
        "trades_reached_tp1": 0,
        "trades_full_stop_before_tp1": 0,
        # Runner efficiency in $ and the exit-reason mix (2026-08-07) - see
        # _exit_bucket/_exit_reason_breakdown.
        "avg_tp1_leg_profit_usdt": 0.0,
        "avg_runner_leg_profit_usdt": 0.0,
        "exit_reason_breakdown": {},
        # Runner-only win/loss/duration/giveback (2026-08-08) - see _runner_metrics.
        "runner_wins": 0,
        "runner_losses": 0,
        "runner_breakeven": 0,
        "runner_win_rate": 0.0,
        "average_runner_duration_seconds": 0.0,
        "runner_giveback_pct_of_tp1": 0.0,
        "max_drawdown_usdt": 0.0,
        "max_drawdown_pct": 0.0,
        "average_time_to_tp1_seconds": 0.0,
        "average_time_to_sl_seconds": 0.0,
        "pct_reached_tp1": 0.0,
        "pct_reached_tp2": 0.0,
        "pct_breakeven_after_tp1": 0.0,
        "total_fees_usdt": 0.0,
        "total_funding_usdt": 0.0,
        # Entries flagged data_quality_issue (e.g. a bad exchange tick/candle feeding a
        # runner exit - see RUNNER_EXIT_PRICE_SANITY_MAX_DEVIATION_PCT) are excluded
        # entirely from every aggregate above rather than corrupting them.
        "data_quality_issues_excluded": 0,
    }


def get_virtual_balance(default_starting_balance: float) -> float:
    """Virtual bankroll for sizing paper trades. Seeded once then evolves
    independently forever after via virtual P&L (net of simulated fees/funding) -
    it never re-syncs to any external balance again."""
    state = _read_json(DEMO_STATE_FILE, {})
    if not isinstance(state, dict) or "virtual_balance" not in state:
        state = {"virtual_balance": float(default_starting_balance), "starting_balance": float(default_starting_balance)}
        _write_json(DEMO_STATE_FILE, state)
    return _safe_float(state.get("virtual_balance"))


def apply_profit_to_virtual_balance(profit: float) -> float:
    state = _read_json(DEMO_STATE_FILE, {})
    if not isinstance(state, dict):
        state = {}
    new_balance = _safe_float(state.get("virtual_balance")) + _safe_float(profit)
    state["virtual_balance"] = new_balance
    _write_json(DEMO_STATE_FILE, state)
    return new_balance


def is_paused() -> bool:
    """2026-08-27: manual-only pause for new opens on the PURE demo book -
    same "Зупинити нові позиції (демо)" / "Відновити нові позиції (демо)"
    Telegram button pair as real_trading_state.is_paused/set_paused, but a
    fully separate flag/file since the two books are meant to be pausable
    independently. No automatic trigger. breakout_shadow_manager's book is
    a different module entirely and is never affected by this flag, same
    "keep collecting regardless" exemption as the weekend/BTC-trend gates."""
    state = _read_json(DEMO_STATE_FILE, {})
    return bool(isinstance(state, dict) and state.get("new_opens_paused"))


def set_paused(paused: bool) -> None:
    state = _read_json(DEMO_STATE_FILE, {})
    if not isinstance(state, dict):
        state = {}
    state["new_opens_paused"] = bool(paused)
    _write_json(DEMO_STATE_FILE, state)


def load_active_trades() -> Dict[str, Any]:
    return _read_json(DEMO_ACTIVE_TRADES_FILE, {})


def save_active_trades(trades: Dict[str, Any]) -> None:
    _write_json(DEMO_ACTIVE_TRADES_FILE, trades)


def load_trade_log() -> List[Dict[str, Any]]:
    return _read_json(DEMO_TRADE_LOG_FILE, [])


def save_trade_log(trade_log: List[Dict[str, Any]]) -> None:
    _write_json(DEMO_TRADE_LOG_FILE, trade_log)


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


def list_active_trades() -> Dict[str, Any]:
    return load_active_trades()


def load_trade_stats() -> Dict[str, Any]:
    return _read_json(DEMO_TRADE_STATS_FILE, {})


def save_trade_stats(stats: Dict[str, Any]) -> None:
    _write_json(DEMO_TRADE_STATS_FILE, stats)


def load_trade_journal() -> Dict[str, Any]:
    return _read_json(DEMO_TRADE_JOURNAL_FILE, {})


def save_trade_journal(journal: Dict[str, Any]) -> None:
    _write_json(DEMO_TRADE_JOURNAL_FILE, journal)


def _log_verification_error(kind: str, trade_id: str, symbol: str, details: Dict[str, Any]) -> None:
    record = {
        "timestamp": _now_iso(),
        "kind": kind,
        "trade_id": trade_id,
        "symbol": symbol,
        "details": details,
    }
    print(f"DEMO VERIFICATION ERROR [{kind}] {symbol} ({trade_id}): {details}")
    try:
        with open(DEMO_VERIFICATION_ERROR_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _verify_fill(
    trade_id: str,
    symbol: str,
    entry_price: float,
    exit_price: float,
    quantity: float,
    side: str,
    gross_profit: float,
    exit_fee: float,
    funding_fee: float,
    net_profit: float,
    profit_percent: float,
    leverage: Optional[int],
) -> None:
    """Independently re-derives this fill's numbers from the raw inputs and flags
    any mismatch - a regression guard proving the simulator's math stays correct,
    not a claim that today's formula is right (that was verified by hand during the
    2026-08-06 audit). Leverage must never appear in this recomputation: it only
    ever sizes quantity/margin at open time, never the price-based percentage."""
    expected_gross = (exit_price - entry_price) * quantity if side == "LONG" else (entry_price - exit_price) * quantity
    if abs(expected_gross - gross_profit) > max(_EPSILON, abs(expected_gross) * 1e-6):
        _log_verification_error(
            "gross_profit_mismatch", trade_id, symbol,
            {"expected": expected_gross, "stored": gross_profit},
        )

    expected_net = gross_profit - exit_fee - funding_fee
    if abs(expected_net - net_profit) > max(_EPSILON, abs(expected_net) * 1e-6):
        _log_verification_error(
            "net_profit_mismatch", trade_id, symbol,
            {"expected": expected_net, "stored": net_profit, "gross": gross_profit, "exit_fee": exit_fee, "funding_fee": funding_fee},
        )

    invested = entry_price * quantity
    expected_percent = (gross_profit / invested * 100.0) if invested else 0.0
    if abs(expected_percent - profit_percent) > 1e-3:
        _log_verification_error(
            "profit_percent_mismatch", trade_id, symbol,
            {"expected": expected_percent, "stored": profit_percent},
        )

    # Leverage-distortion guard: a raw price-move percent must never come out
    # scaled by leverage (e.g. a 1% move must never be reported as ~25%).
    price_move_pct = abs(exit_price - entry_price) / entry_price * 100.0 if entry_price else 0.0
    if leverage and price_move_pct > 0 and abs(profit_percent) > price_move_pct * 1.5 + 1e-3:
        _log_verification_error(
            "leverage_distorted_percent", trade_id, symbol,
            {"profit_percent": profit_percent, "raw_price_move_pct": price_move_pct, "leverage": leverage},
        )

    if exit_fee < -_EPSILON or funding_fee < -_EPSILON:
        _log_verification_error(
            "negative_fee", trade_id, symbol,
            {"exit_fee": exit_fee, "funding_fee": funding_fee},
        )


def _compute_fee(notional: float) -> float:
    return abs(notional) * (DEMO_TAKER_FEE_PCT / 100.0)


def _compute_funding(notional: float, held_since: Any, closed_at: Any) -> float:
    start = _parse_iso(held_since)
    end = _parse_iso(closed_at)
    if start is None or end is None:
        return 0.0
    held_hours = max((end - start).total_seconds() / 3600.0, 0.0)
    return abs(notional) * (DEMO_FUNDING_RATE_PCT_PER_8H / 100.0) * (held_hours / 8.0)


def append_trade_log(entry: Dict[str, Any]) -> None:
    trade_log = load_trade_log()
    trade_log.append(entry)
    save_trade_log(trade_log)
    summarize_trade_log()


def _journal_defaults(active_trade: Dict[str, Any]) -> Dict[str, Any]:
    take_profits = active_trade.get("take_profits") or {}
    return {
        "trade_id": active_trade.get("trade_id"),
        "symbol": active_trade.get("symbol"),
        "side": active_trade.get("side"),
        "opened_at": active_trade.get("opened_at"),
        "entry_price": active_trade.get("entry_price"),
        "margin": active_trade.get("margin"),
        "leverage": active_trade.get("leverage"),
        "quantity": active_trade.get("quantity"),
        "entry_fee_usdt": active_trade.get("entry_fee"),
        "planned_risk_usdt": active_trade.get("planned_risk_usdt"),
        "tp1_price": take_profits.get("tp1"),
        "tp2_price": take_profits.get("tp2"),
        "sl_price": active_trade.get("stop_loss"),
        "tp1_hit_at": None,
        "tp2_hit_at": None,
        "sl_hit_at": None,
        "breakeven_moved_at": None,
        "breakeven_stop_price": None,
        "last_tp_reached": None,
        "status": "OPEN",
        "close_reason": None,
        "closed_at": None,
        "realized_profit_usdt": 0.0,
        "total_fees_usdt": _safe_float(active_trade.get("entry_fee")),
        "total_funding_usdt": 0.0,
        "final_profit_usdt": None,
        "final_profit_pct_of_margin": None,
    }


def _journal_add_open(active_trade: Dict[str, Any]) -> None:
    journal = load_trade_journal()
    trade_id = active_trade.get("trade_id")
    journal[trade_id] = _journal_defaults(active_trade)
    save_trade_journal(journal)


def _journal_record_fill(
    trade_id: str,
    tp_key: Optional[str],
    reason: Optional[str],
    timestamp: str,
    profit: float,
    fee: float,
    funding_fee: float,
    is_final: bool,
    margin: Optional[float],
) -> None:
    journal = load_trade_journal()
    row = journal.get(trade_id)
    if not isinstance(row, dict):
        return

    reason_text = str(reason or "")
    if tp_key in ("tp1", "tp2"):
        row[f"{tp_key}_hit_at"] = timestamp
        row["last_tp_reached"] = tp_key
    elif "sl_hit" in reason_text or "dust_sweep" in reason_text:
        row["sl_hit_at"] = timestamp

    row["realized_profit_usdt"] = _safe_float(row.get("realized_profit_usdt")) + _safe_float(profit)
    row["total_fees_usdt"] = _safe_float(row.get("total_fees_usdt")) + _safe_float(fee)
    row["total_funding_usdt"] = _safe_float(row.get("total_funding_usdt")) + _safe_float(funding_fee)

    if is_final:
        row["status"] = "CLOSED"
        row["close_reason"] = reason
        row["closed_at"] = timestamp
        row["final_profit_usdt"] = row["realized_profit_usdt"]
        margin_value = margin if margin else _safe_float(row.get("margin"))
        row["final_profit_pct_of_margin"] = (
            round(row["realized_profit_usdt"] / margin_value * 100.0, 4) if margin_value else None
        )

    journal[trade_id] = row
    save_trade_journal(journal)


def _journal_mark_breakeven(trade_id: str, stop_price: float, timestamp: str) -> None:
    journal = load_trade_journal()
    row = journal.get(trade_id)
    if not isinstance(row, dict):
        return
    row["breakeven_moved_at"] = timestamp
    row["breakeven_stop_price"] = stop_price
    journal[trade_id] = row
    save_trade_journal(journal)


def verify_trade_consistency(trade_id: str) -> bool:
    """Recomputes a trade's total realized profit straight from the raw event log
    and compares it against the consolidated journal row - catches drift between
    the two files (e.g. a profit applied to the balance but never reflected in the
    per-trade journal, or vice versa). Returns True if consistent."""
    trade_log = load_trade_log()
    log_total = sum(
        _safe_float(e.get("profit"))
        for e in trade_log
        if e.get("trade_id") == trade_id and e.get("event") in ("close", "partial_close")
    )
    journal = load_trade_journal()
    row = journal.get(trade_id)
    if not isinstance(row, dict):
        return True

    journal_total = _safe_float(row.get("realized_profit_usdt"))
    if abs(log_total - journal_total) > max(_EPSILON, abs(log_total) * 1e-6):
        symbol = str(row.get("symbol") or trade_id)
        _log_verification_error(
            "journal_log_drift", trade_id, symbol,
            {"trade_log_total": log_total, "journal_total": journal_total},
        )
        return False
    return True


def summarize_trade_log() -> Dict[str, Any]:
    trade_log = load_trade_log()
    saved_stats = load_trade_stats()
    tracking_since = saved_stats.get("tracking_since") if isinstance(saved_stats, dict) else None
    if not tracking_since and trade_log:
        tracking_since = trade_log[0].get("timestamp")

    summary = _default_trade_stats(tracking_since)
    durations = []

    by_trade: Dict[str, List[Dict[str, Any]]] = {}
    for entry in trade_log:
        event = entry.get("event")
        if entry.get("timestamp"):
            summary["last_event_at"] = entry.get("timestamp")

        by_trade.setdefault(entry.get("trade_id"), []).append(entry)

        if event == "open":
            summary["total_opens"] += 1
            summary["total_fees_usdt"] += _safe_float(entry.get("entry_fee"))
        elif event == "close":
            if entry.get("data_quality_issue"):
                summary["data_quality_issues_excluded"] += 1
                continue
            summary["total_closes"] += 1
            profit = _safe_float(entry.get("profit"))
            summary["profit"] += profit
            summary["total_fees_usdt"] += _safe_float(entry.get("exit_fee"))
            summary["total_funding_usdt"] += _safe_float(entry.get("funding_fee"))
            if profit > 0:
                summary["wins"] += 1
                summary["close_wins"] += 1
            elif profit < 0:
                summary["losses"] += 1
                summary["close_losses"] += 1
            else:
                summary["breakeven"] += 1
                summary["close_breakeven"] += 1
            if entry.get("duration_seconds") is not None:
                durations.append(entry["duration_seconds"])
        elif event == "partial_close":
            if entry.get("data_quality_issue"):
                summary["data_quality_issues_excluded"] += 1
                continue
            summary["partial_closes"] += 1
            profit = _safe_float(entry.get("profit"))
            summary["partial_profit"] += profit
            summary["profit"] += profit
            summary["total_fees_usdt"] += _safe_float(entry.get("exit_fee"))
            summary["total_funding_usdt"] += _safe_float(entry.get("funding_fee"))
            if profit > 0:
                summary["wins"] += 1
            elif profit < 0:
                summary["losses"] += 1
            else:
                summary["breakeven"] += 1

    total_closes = summary["total_closes"]
    realized_events = int(total_closes + summary["partial_closes"])
    summary["realized_events"] = realized_events
    summary["win_rate"] = round((summary["wins"] / realized_events * 100.0), 2) if realized_events else 0.0
    summary["close_win_rate"] = round((summary["close_wins"] / total_closes * 100.0), 2) if total_closes else 0.0
    summary["average_profit"] = round(summary["profit"] / realized_events, 6) if realized_events else 0.0
    summary["profit_usdt"] = round(summary["profit"], 6)
    summary["average_profit_usdt"] = round(summary["average_profit"], 6)
    summary["average_duration_seconds"] = round(sum(durations) / len(durations), 1) if durations else 0.0
    summary["total_duration_seconds"] = int(sum(durations)) if durations else 0

    _summarize_per_trade(by_trade, summary)

    save_trade_stats(summary)
    return summary


def _exit_bucket(reached_tp1: bool, close_reason: Optional[str]) -> str:
    """Buckets a closed trade by how it actually ended, so exit-reason mix is
    visible in stats (e.g. "is the runner leg almost always closed by the
    trailing stop, or mostly by a momentum exit?"). The close reasons actually
    produced by the real demo/runner code (demo_engine.py) are: sl_hit before
    breakeven is moved, timeout_exit (2026-08-08, a pre-TP1 stale-position exit)
    also before breakeven, trailing_stop_hit and momentum_exit_* after - "other"
    is a catch-all for anything else (e.g. a manual/external close reason)."""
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
    """Runner-only diagnostics (2026-08-08) - is the trailing stop/momentum exit
    actually adding to TP1's profit, giving it back, or just breaking even? Only
    meaningful for trades that reached TP1 (a runner leg only exists past that
    point).

    2026-08-21: `runner_win_rate`/`runner_wins`/`runner_losses` are a binary
    profit>0/<0 split - NOT a measure of the runner logic's predictive skill. By
    construction SL moves to breakeven the instant TP1 fills and the trailing
    stop only ever ratchets favorably, so the runner leg's downside is capped at
    ~breakeven (a few cents of fees/funding) while its upside is uncapped - a
    real check on 44 closed runners confirmed exactly this: 2 losses of
    -$0.0155/-$0.0254 (both trailing_stop_hit right near entry) vs 42 wins
    spanning $0.22-$8.69. A ~95% "win rate" here mostly reflects that the
    breakeven-anchor mechanism is working, not that the runner correctly
    predicts trend continuation - kept for backward compat (see
    `runner_positive_close_rate` below for the same number under an honest
    name) and because it's still a legitimate answer to "does the runner ever
    meaningfully lose," just not to "is the runner smart." avg/median/total
    profit and the trailing-vs-momentum exit split are more informative for
    judging the mechanism's actual dollar contribution."""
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
        # % of TP1's average profit that the runner leg gives back on average - only
        # defined when TP1 was profitable and the runner leg was net negative;
        # otherwise there's nothing to "give back" so this stays 0.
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
    """Same core per-trade metrics as the top-level summary (win rate/profit
    factor/expectancy/RR/max drawdown), computed for one subgroup of closed
    trades - used for the by_strategy breakdown (ТЗ section 16: each strategy's
    performance judged on its own, not blended with the others)."""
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


def _summarize_per_trade(by_trade: Dict[str, List[Dict[str, Any]]], summary: Dict[str, Any]) -> None:
    """Per-TRADE aggregation (one data point per trade_id) - this is what
    win_rate/profit_factor/expectancy should actually be judged on, since the
    event-level fields above count every partial TP fill as its own win/loss and
    materially overstate win rate for a strategy that splits exits across levels."""
    closed_trades = []
    for trade_id, events in by_trade.items():
        close_event = next((e for e in events if e.get("event") == "close" and not e.get("data_quality_issue")), None)
        if close_event is None:
            continue

        open_event = next((e for e in events if e.get("event") == "open"), None)
        net_profit = sum(
            _safe_float(e.get("profit"))
            for e in events
            if e.get("event") in ("close", "partial_close") and not e.get("data_quality_issue")
        )
        entry_fee = _safe_float(open_event.get("entry_fee")) if open_event else 0.0
        planned_risk = _safe_float(open_event.get("planned_risk_usdt")) if open_event else 0.0
        reached = {tp: any(e.get("reason") == f"{tp}_hit" for e in events) for tp in ("tp1", "tp2")}
        tp1_event = next((e for e in events if e.get("reason") == "tp1_hit"), None)
        sl_events = [e for e in events if e.get("event") == "close" and "sl_hit" in str(e.get("reason") or "")]

        # Per-leg profit, so RR can be judged separately for the fixed TP1 (75% qty,
        # always exits at the same fixed price/RR structure) versus the runner (the
        # remaining 25%, closed by whatever the final close event's reason is -
        # trailing_stop_hit, a momentum exit, or the original SL if TP1 was never
        # reached at all) - a low blended average_rr could come from either leg, or
        # from trades that never reach TP1, and this is the only way to tell which.
        tp1_leg_profit = sum(
            _safe_float(e.get("profit"))
            for e in events
            if e.get("event") == "partial_close" and e.get("reason") == "tp1_hit" and not e.get("data_quality_issue")
        )
        runner_leg_profit = _safe_float(close_event.get("profit"))

        closed_trades.append(
            {
                "trade_id": trade_id,
                "strategy": (open_event.get("meta") or {}).get("strategy") if open_event else None,
                "net_profit": net_profit - entry_fee,
                "planned_risk": planned_risk,
                "reached": reached,
                "tp1_leg_profit": tp1_leg_profit,
                "runner_leg_profit": runner_leg_profit,
                "close_reason": close_event.get("reason"),
                "runner_duration_seconds": (
                    (_parse_iso(close_event.get("timestamp")) - _parse_iso(tp1_event.get("timestamp"))).total_seconds()
                    if tp1_event and _parse_iso(close_event.get("timestamp")) and _parse_iso(tp1_event.get("timestamp"))
                    else None
                ),
                "time_to_tp1": (
                    (_parse_iso(tp1_event.get("timestamp")) - _parse_iso(open_event.get("timestamp"))).total_seconds()
                    if tp1_event and open_event and _parse_iso(tp1_event.get("timestamp")) and _parse_iso(open_event.get("timestamp"))
                    else None
                ),
                "time_to_sl": (
                    _safe_float(sl_events[0].get("duration_seconds")) if sl_events and sl_events[0].get("duration_seconds") is not None else None
                ),
                "closed_at": close_event.get("timestamp"),
                # "Breakeven after TP1" is a price-level fact (the final close's exit
                # price sits at/near entry, i.e. the SL was moved to breakeven and later
                # hit) - NOT the same as the whole trade's net $ profit being ~0, which
                # it usually isn't once TP1's own profit is included.
                "is_breakeven_after_tp1": (
                    bool(reached["tp1"])
                    and open_event is not None
                    and abs(_safe_float(close_event.get("exit_price")) - _safe_float(open_event.get("entry_price")))
                    <= max(1e-9, abs(_safe_float(open_event.get("entry_price"))) * 0.001)
                ),
            }
        )

    n = len(closed_trades)
    summary["closed_trades"] = n
    if n == 0:
        return

    wins = [t for t in closed_trades if t["net_profit"] > 0]
    losses = [t for t in closed_trades if t["net_profit"] < 0]
    be = [t for t in closed_trades if t["net_profit"] == 0]

    summary["trade_wins"] = len(wins)
    summary["trade_losses"] = len(losses)
    summary["trade_breakeven"] = len(be)
    summary["trade_win_rate"] = round(len(wins) / n * 100.0, 2)

    gross_win = sum(t["net_profit"] for t in wins)
    gross_loss = sum(t["net_profit"] for t in losses)
    summary["profit_factor"] = round(gross_win / abs(gross_loss), 4) if gross_loss else (round(gross_win, 4) if gross_win else 0.0)
    summary["expectancy_usdt"] = round(sum(t["net_profit"] for t in closed_trades) / n, 4)

    rr_values = [t["net_profit"] / t["planned_risk"] for t in closed_trades if t["planned_risk"] > 0]
    summary["average_rr"] = round(sum(rr_values) / len(rr_values), 4) if rr_values else 0.0

    # RR split by leg (see the tp1_leg_profit/runner_leg_profit comment above) -
    # tp1_leg/runner_leg only cover trades that actually reached TP1 (the runner
    # leg didn't exist before that); full_stop covers trades stopped out before
    # ever reaching TP1, where the whole position exits as a single leg.
    tp1_leg_trades = [t for t in closed_trades if t["reached"]["tp1"]]
    full_stop_trades = [t for t in closed_trades if not t["reached"]["tp1"]]
    tp1_leg_rr_values = [t["tp1_leg_profit"] / t["planned_risk"] for t in tp1_leg_trades if t["planned_risk"] > 0]
    runner_leg_rr_values = [t["runner_leg_profit"] / t["planned_risk"] for t in tp1_leg_trades if t["planned_risk"] > 0]
    full_stop_rr_values = [t["runner_leg_profit"] / t["planned_risk"] for t in full_stop_trades if t["planned_risk"] > 0]
    summary["trades_reached_tp1"] = len(tp1_leg_trades)
    summary["trades_full_stop_before_tp1"] = len(full_stop_trades)
    summary["average_rr_tp1_leg"] = round(sum(tp1_leg_rr_values) / len(tp1_leg_rr_values), 4) if tp1_leg_rr_values else 0.0
    summary["average_rr_runner_leg"] = round(sum(runner_leg_rr_values) / len(runner_leg_rr_values), 4) if runner_leg_rr_values else 0.0
    summary["average_rr_full_stop"] = round(sum(full_stop_rr_values) / len(full_stop_rr_values), 4) if full_stop_rr_values else 0.0

    # Runner efficiency in raw $ (same leg split as above, dollar terms instead of
    # R-multiple) - answers "does the runner add to TP1's profit, or give it back?"
    summary["avg_tp1_leg_profit_usdt"] = (
        round(sum(t["tp1_leg_profit"] for t in tp1_leg_trades) / len(tp1_leg_trades), 4) if tp1_leg_trades else 0.0
    )
    summary["avg_runner_leg_profit_usdt"] = (
        round(sum(t["runner_leg_profit"] for t in tp1_leg_trades) / len(tp1_leg_trades), 4) if tp1_leg_trades else 0.0
    )
    # How each closed trade actually ended - see _exit_bucket for the 5 buckets.
    summary["exit_reason_breakdown"] = _exit_reason_breakdown(closed_trades)
    summary.update(_runner_metrics(tp1_leg_trades, summary["avg_tp1_leg_profit_usdt"], summary["avg_runner_leg_profit_usdt"]))

    # Equity curve anchored to the actual starting bankroll (config.
    # DEMO_STARTING_BALANCE_USD), not to cumulative-P&L-since-tracking-began -
    # the old version started both running/peak at 0.0, so peak could be a tiny
    # few-dollar number early on (right after the first winning trade), and any
    # later loss relative to that tiny peak produced a physically meaningless
    # >100% "drawdown" (e.g. the reported 516.99%). Peak can never be <=0 now, so
    # the ratio can never blow up like that again.
    ordered = sorted(closed_trades, key=lambda t: t["closed_at"] or "")
    running = float(DEMO_STARTING_BALANCE_USD)
    peak = float(DEMO_STARTING_BALANCE_USD)
    max_dd = 0.0
    max_dd_pct = 0.0
    for t in ordered:
        running += t["net_profit"]
        if running > peak:
            peak = running
        drawdown = peak - running
        if drawdown > max_dd:
            max_dd = drawdown
            max_dd_pct = (drawdown / peak * 100.0) if peak > 0 else 0.0
    summary["max_drawdown_usdt"] = round(max_dd, 4)
    summary["max_drawdown_pct"] = round(max_dd_pct, 2)

    tp1_times = [t["time_to_tp1"] for t in closed_trades if t["time_to_tp1"] is not None]
    sl_times = [t["time_to_sl"] for t in closed_trades if t["time_to_sl"] is not None and t["net_profit"] < 0]
    summary["average_time_to_tp1_seconds"] = round(sum(tp1_times) / len(tp1_times), 1) if tp1_times else 0.0
    summary["average_time_to_sl_seconds"] = round(sum(sl_times) / len(sl_times), 1) if sl_times else 0.0

    by_strategy: Dict[str, Any] = {}
    strategy_groups: Dict[str, List[Dict[str, Any]]] = {}
    for t in closed_trades:
        strategy_groups.setdefault(t.get("strategy") or "unknown", []).append(t)
    for strategy_id, trades in strategy_groups.items():
        by_strategy[strategy_id] = _metrics_for_trade_group(trades)
    summary["by_strategy"] = by_strategy

    for tp in ("tp1", "tp2"):
        reached_count = sum(1 for t in closed_trades if t["reached"][tp])
        summary[f"pct_reached_{tp}"] = round(reached_count / n * 100.0, 2)

    tp1_reached_trades = [t for t in closed_trades if t["reached"]["tp1"]]
    if tp1_reached_trades:
        be_count = sum(1 for t in tp1_reached_trades if t["is_breakeven_after_tp1"])
        summary["pct_breakeven_after_tp1"] = round(be_count / len(tp1_reached_trades) * 100.0, 2)


def open_trade(
    symbol: str,
    side: str,
    entry_price: float,
    quantity: float,
    stop_loss: Optional[float] = None,
    take_profits: Optional[Dict[str, Any]] = None,
    leverage: Optional[int] = None,
    margin: Optional[float] = None,
    position_mode: str = "hedge",
    order_id: Optional[str] = None,
    trade_id: Optional[str] = None,
    account_info: Optional[Dict[str, Any]] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    trade_id = trade_id or _make_trade_id(symbol)
    now = _now_iso()

    notional = float(entry_price) * float(quantity)
    entry_fee = _compute_fee(notional)
    planned_risk_usdt = abs(float(entry_price) - float(stop_loss)) * float(quantity) if stop_loss else 0.0

    active_trade = {
        "trade_id": trade_id,
        "symbol": symbol,
        "side": side,
        "entry_price": float(entry_price),
        "quantity": float(quantity),
        "stop_loss": stop_loss,
        "take_profits": take_profits or {},
        "leverage": leverage,
        "margin": margin,
        "entry_fee": entry_fee,
        "planned_risk_usdt": planned_risk_usdt,
        "last_funding_at": now,
        "position_mode": position_mode,
        "order_id": order_id,
        "status": "OPEN",
        "opened_at": now,
        "account_info": account_info or {},
        "meta": meta or {"source": "DEMO"},
    }
    add_active_trade(symbol, active_trade)
    _journal_add_open(active_trade)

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
        "margin": margin,
        "entry_fee": entry_fee,
        "planned_risk_usdt": planned_risk_usdt,
        "position_mode": position_mode,
        "order_id": order_id,
        "status": "OPEN",
        "meta": meta or {"source": "DEMO"},
        "source": "DEMO",
    }
    append_trade_log(entry)
    apply_profit_to_virtual_balance(-entry_fee)
    return active_trade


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
        raise KeyError(f"No active demo trade found for symbol: {symbol}")

    quantity = float(quantity or active_trade.get("quantity", 0))
    entry_price = float(active_trade["entry_price"])
    side = active_trade["side"]
    closed_at = closed_at or _now_iso()
    leverage = active_trade.get("leverage")
    margin = active_trade.get("margin")

    position_side = "LONG" if str(side).upper() in ("LONG", "BUY") else "SHORT"
    if position_side == "LONG":
        gross_profit = (float(exit_price) - entry_price) * quantity
    else:
        gross_profit = (entry_price - float(exit_price)) * quantity

    exit_notional = float(exit_price) * quantity
    exit_fee = _compute_fee(exit_notional)
    funding_fee = _compute_funding(exit_notional, active_trade.get("last_funding_at") or active_trade.get("opened_at"), closed_at)
    profit = gross_profit - exit_fee - funding_fee

    invested = entry_price * quantity
    profit_percent = (gross_profit / invested * 100) if invested else 0.0
    duration_seconds = None
    try:
        opened_at = datetime.fromisoformat(active_trade["opened_at"].replace("Z", ""))
        closed_dt = datetime.fromisoformat(closed_at.replace("Z", ""))
        duration_seconds = int((closed_dt - opened_at).total_seconds())
    except Exception:
        duration_seconds = None

    _verify_fill(
        active_trade["trade_id"], symbol, entry_price, float(exit_price), quantity, position_side,
        gross_profit, exit_fee, funding_fee, profit, profit_percent, leverage,
    )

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
        "leverage": leverage,
        "margin": margin,
        "gross_profit": gross_profit,
        "exit_fee": exit_fee,
        "funding_fee": funding_fee,
        "profit": profit,
        "profit_percent": profit_percent,
        "roi_percent": round(profit / margin * 100.0, 4) if margin else None,
        "duration_seconds": duration_seconds,
        "reason": reason,
        "status": "CLOSED",
        "meta": close_meta or {},
        "source": "DEMO",
    }
    append_trade_log(entry)
    remove_active_trade(symbol)
    apply_profit_to_virtual_balance(profit)
    _journal_record_fill(
        active_trade["trade_id"], tp_key=None, reason=reason, timestamp=closed_at,
        profit=profit, fee=exit_fee, funding_fee=funding_fee, is_final=True, margin=margin,
    )
    verify_trade_consistency(active_trade["trade_id"])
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
        raise KeyError(f"No active demo trade found for symbol: {symbol}")

    initial_qty = float(active_trade.get("quantity", 0.0))
    quantity = float(quantity or 0.0)
    if quantity <= 0:
        raise ValueError("Partial close quantity must be positive")

    quantity = min(quantity, initial_qty)
    entry_price = float(active_trade["entry_price"])
    side = active_trade["side"]
    closed_at = closed_at or _now_iso()
    leverage = active_trade.get("leverage")
    margin = active_trade.get("margin")

    position_side = "LONG" if str(side).upper() in ("LONG", "BUY") else "SHORT"
    if position_side == "LONG":
        gross_profit = (float(exit_price) - entry_price) * quantity
    else:
        gross_profit = (entry_price - float(exit_price)) * quantity

    exit_notional = float(exit_price) * quantity
    exit_fee = _compute_fee(exit_notional)
    funding_fee = _compute_funding(exit_notional, active_trade.get("last_funding_at") or active_trade.get("opened_at"), closed_at)
    profit = gross_profit - exit_fee - funding_fee

    invested = entry_price * quantity
    profit_percent = (gross_profit / invested * 100) if invested else 0.0

    tp_key = None
    reason_text = str(reason or "")
    for candidate in ("tp1", "tp2"):
        if reason_text.startswith(candidate):
            tp_key = candidate
            break

    _verify_fill(
        active_trade["trade_id"], symbol, entry_price, float(exit_price), quantity, position_side,
        gross_profit, exit_fee, funding_fee, profit, profit_percent, leverage,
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
        "leverage": leverage,
        "margin": margin,
        "gross_profit": gross_profit,
        "exit_fee": exit_fee,
        "funding_fee": funding_fee,
        "profit": profit,
        "profit_percent": profit_percent,
        "roi_percent": round(profit / margin * 100.0, 4) if margin else None,
        "reason": reason,
        "status": "PARTIAL_CLOSED",
        "meta": close_meta or {},
        "source": "DEMO",
    }
    append_trade_log(entry)

    remaining_qty = max(initial_qty - quantity, 0.0)
    active_trade["quantity"] = remaining_qty
    active_trade["last_funding_at"] = closed_at
    add_active_trade(symbol, active_trade)
    apply_profit_to_virtual_balance(profit)
    _journal_record_fill(
        active_trade["trade_id"], tp_key=tp_key, reason=reason, timestamp=closed_at,
        profit=profit, fee=exit_fee, funding_fee=funding_fee, is_final=False, margin=margin,
    )
    return entry


def update_trade(symbol: str, updates: Dict[str, Any]) -> Dict[str, Any]:
    active_trade = get_active_trade(symbol)
    if active_trade is None:
        raise KeyError(f"No active demo trade found for symbol: {symbol}")

    active_trade.update(updates)
    add_active_trade(symbol, active_trade)
    return active_trade


def move_stop_to_breakeven(symbol: str, new_stop_price: float) -> Dict[str, Any]:
    """Centralizes the breakeven move so the consolidated per-trade journal
    (breakeven_moved_at/breakeven_stop_price) can never drift out of sync with
    active_trades - callers should use this instead of a raw update_trade for
    this specific transition."""
    active_trade = get_active_trade(symbol)
    if active_trade is None:
        raise KeyError(f"No active demo trade found for symbol: {symbol}")

    active_trade["stop_loss"] = new_stop_price
    meta = active_trade.get("meta") or {}
    meta["be_moved"] = True
    active_trade["meta"] = meta
    add_active_trade(symbol, active_trade)
    _journal_mark_breakeven(active_trade["trade_id"], new_stop_price, _now_iso())
    return active_trade
