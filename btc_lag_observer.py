"""Passive BTC move-replication/lag observer (2026-08-22 follow-up).

btc_correlation_observer.py answers "how correlated is this coin with BTC
overall" from hourly candles - it can't see anything below ~1h resolution.
After a correlated cluster of 4 demo sl_hits within ~90 seconds (a ~0.7% BTC
dip 09:45-10:15 UTC swept several LONG trend positions at once), the user
asked a narrower, sharper question: when BTC makes a short, sudden move, what
FRACTION of that move does a given coin actually replicate, and after how
much delay? The user explicitly accepted 30s as the finest usable resolution
(can't catch the same second with REST polling anyway).

Mechanism: poll BTC's price every BTC_LAG_POLL_SECONDS. When the move since
the last poll exceeds BTC_LAG_MOVE_THRESHOLD_PCT, snapshot a small watchlist
of already-known-correlated coins (top N by mean_corr_btc from
btc_eth_correlation_history.json) as the anchor for a new "event", then
re-check each watched symbol at every horizon in BTC_LAG_HORIZONS_SECONDS,
recording what % of BTC's original move it had replicated by then
(pct_of_btc_move = symbol_move_pct / btc_move_pct). Once every horizon for a
record is filled, it moves from the pending file into the history file.

Purely observational - never touches a trade decision, same discipline as
every other *_observer.py module this session.
"""

import json
import os
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

RESEARCH_DIR = "research"
STATE_FILE = os.path.join(RESEARCH_DIR, "btc_lag_observer_state.json")
PENDING_FILE = os.path.join(RESEARCH_DIR, "btc_lag_pending.json")
HISTORY_FILE = os.path.join(RESEARCH_DIR, "btc_lag_history.json")
CORRELATION_HISTORY_FILE = os.path.join(RESEARCH_DIR, "btc_eth_correlation_history.json")
HISTORY_MAX = 20000

BTC_SYMBOL = "BTC-USDT"


def _now() -> datetime:
    return datetime.utcnow()


def _now_iso(dt: Optional[datetime] = None) -> str:
    return (dt or _now()).replace(microsecond=0).isoformat() + "Z"


def _parse_iso(ts: Any) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(str(ts).replace("Z", ""))
    except Exception:
        return None


def _ensure_dir() -> None:
    os.makedirs(RESEARCH_DIR, exist_ok=True)


def _read_json(path: str, default: Any) -> Any:
    _ensure_dir()
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return default


def _write_json(path: str, payload: Any) -> None:
    _ensure_dir()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _load_state() -> Dict[str, Any]:
    data = _read_json(STATE_FILE, {})
    return data if isinstance(data, dict) else {}


def _save_state(state: Dict[str, Any]) -> None:
    _write_json(STATE_FILE, state)


def _load_pending() -> List[Dict[str, Any]]:
    data = _read_json(PENDING_FILE, [])
    return data if isinstance(data, list) else []


def _save_pending(pending: List[Dict[str, Any]]) -> None:
    _write_json(PENDING_FILE, pending)


def _load_history() -> List[Dict[str, Any]]:
    data = _read_json(HISTORY_FILE, [])
    return data if isinstance(data, list) else []


def _save_history(history: List[Dict[str, Any]]) -> None:
    _write_json(HISTORY_FILE, history)


def _extract_ticker_price(payload: Any) -> Optional[float]:
    if isinstance(payload, dict):
        for key in ("lastPrice", "price", "close"):
            value = payload.get(key)
            if value not in (None, ""):
                try:
                    return float(value)
                except (TypeError, ValueError):
                    continue
    return None


def get_watchlist(size: int, min_observations: int = 2) -> List[str]:
    """Top `size` symbols by mean_corr_btc, from whatever the correlation
    observer has accumulated so far - self-updating, no hardcoded coin list.
    Returns [] if the correlation observer hasn't produced enough data yet
    (nothing to watch, poll() then only tracks BTC's own price)."""
    history = _read_json(CORRELATION_HISTORY_FILE, [])
    if not isinstance(history, list) or not history:
        return []

    by_symbol: Dict[str, List[float]] = {}
    for row in history:
        if not isinstance(row, dict):
            continue
        symbol = row.get("symbol")
        corr = row.get("corr_btc")
        if not symbol or corr is None:
            continue
        by_symbol.setdefault(symbol, []).append(corr)

    ranked = [
        (symbol, sum(corrs) / len(corrs))
        for symbol, corrs in by_symbol.items()
        if len(corrs) >= min_observations
    ]
    ranked.sort(key=lambda item: -item[1])
    return [symbol for symbol, _ in ranked[:size]]


def _fetch_price(client, symbol: str) -> Optional[float]:
    try:
        return _extract_ticker_price(client.get_ticker(symbol))
    except Exception:
        return None


def poll(
    client,
    watchlist: Optional[List[str]] = None,
    poll_seconds: float = 30.0,
    move_threshold_pct: float = 0.15,
    horizons_seconds: Tuple[int, ...] = (30, 60, 120, 300),
    now: Optional[datetime] = None,
) -> Optional[Dict[str, Any]]:
    """One tick: detect a BTC move since the last poll, open new pending
    records on a notable move, and advance/mature any already-pending
    records whose next horizon is due. Safe to call frequently - internally
    throttled by poll_seconds via the persisted state file, and each call
    only fetches BTC's ticker plus, at most, one ticker per unique symbol
    that actually has something due this tick (never the whole watchlist on
    every call). Returns a small summary dict for optional logging, or None
    if nothing happened (too soon to poll again, no move, nothing matured)."""
    now = now or _now()
    state = _load_state()
    last_poll_at = _parse_iso(state.get("last_poll_at"))
    if last_poll_at is not None and (now - last_poll_at).total_seconds() < poll_seconds:
        return None

    btc_price = _fetch_price(client, BTC_SYMBOL)
    if btc_price is None or btc_price <= 0:
        return None

    last_btc_price = state.get("last_btc_price")
    move_pct = None
    if isinstance(last_btc_price, (int, float)) and last_btc_price > 0:
        move_pct = (btc_price - last_btc_price) / last_btc_price * 100.0

    state["last_btc_price"] = btc_price
    state["last_poll_at"] = _now_iso(now)
    _save_state(state)

    pending = _load_pending()
    event_opened = False

    if move_pct is not None and abs(move_pct) >= move_threshold_pct:
        event_opened = True
        event_id = uuid.uuid4().hex
        symbols = watchlist if watchlist is not None else get_watchlist(15)
        for symbol in symbols:
            symbol_price = _fetch_price(client, symbol)
            if symbol_price is None or symbol_price <= 0:
                continue
            pending.append({
                "id": uuid.uuid4().hex,
                "event_id": event_id,
                "symbol": symbol,
                "anchor_time": _now_iso(now),
                "anchor_price": symbol_price,
                "btc_move_pct": round(move_pct, 4),
                "btc_anchor_price": btc_price,
                "horizons": {str(h): None for h in horizons_seconds},
            })

    due_symbols = set()
    for record in pending:
        anchor_time = _parse_iso(record.get("anchor_time"))
        if anchor_time is None:
            continue
        horizons = record.get("horizons") or {}
        for horizon_str, value in horizons.items():
            if value is not None:
                continue
            try:
                horizon = int(horizon_str)
            except (TypeError, ValueError):
                continue
            if now >= anchor_time + timedelta(seconds=horizon):
                due_symbols.add(record["symbol"])

    prices_now: Dict[str, float] = {}
    for symbol in due_symbols:
        price = _fetch_price(client, symbol)
        if price is not None and price > 0:
            prices_now[symbol] = price

    matured: List[Dict[str, Any]] = []
    still_pending: List[Dict[str, Any]] = []
    horizons_filled = 0
    for record in pending:
        anchor_time = _parse_iso(record.get("anchor_time"))
        horizons = record.get("horizons") or {}
        symbol = record.get("symbol")
        anchor_price = record.get("anchor_price")
        current_price = prices_now.get(symbol)

        if anchor_time is not None and current_price and anchor_price:
            for horizon_str, value in list(horizons.items()):
                if value is not None:
                    continue
                horizon = int(horizon_str)
                if now < anchor_time + timedelta(seconds=horizon):
                    continue
                symbol_move_pct = (current_price - anchor_price) / anchor_price * 100.0
                btc_move_pct = record.get("btc_move_pct") or 0.0
                pct_of_btc_move = (symbol_move_pct / btc_move_pct) if btc_move_pct else None
                horizons[horizon_str] = {
                    "symbol_move_pct": round(symbol_move_pct, 4),
                    "pct_of_btc_move": round(pct_of_btc_move, 4) if pct_of_btc_move is not None else None,
                }
                horizons_filled += 1

        record["horizons"] = horizons
        if all(v is not None for v in horizons.values()):
            matured.append(record)
        else:
            still_pending.append(record)

    if matured:
        history = _load_history()
        history.extend(matured)
        del history[:-HISTORY_MAX]
        _save_history(history)

    _save_pending(still_pending)

    if not event_opened and not matured and not horizons_filled:
        return None

    return {
        "timestamp": _now_iso(now),
        "btc_move_pct": round(move_pct, 4) if move_pct is not None else None,
        "event_opened": event_opened,
        "matured": len(matured),
        "pending_count": len(still_pending),
    }


def summarize_symbol_lag(symbol: str, min_n: int = 2) -> Optional[Dict[str, Any]]:
    """On-demand report (not wired into anything automatic) - for each
    horizon, average % of BTC's move this symbol had replicated by then,
    across every matured observation so far. Read manually once enough
    history accumulates."""
    history = _load_history()
    rows = [r for r in history if r.get("symbol") == symbol]
    if len(rows) < min_n:
        return None

    by_horizon: Dict[str, List[float]] = {}
    for row in rows:
        for horizon_str, result in (row.get("horizons") or {}).items():
            if isinstance(result, dict) and result.get("pct_of_btc_move") is not None:
                by_horizon.setdefault(horizon_str, []).append(result["pct_of_btc_move"])

    summary = {
        "symbol": symbol,
        "n_observations": len(rows),
        "by_horizon_seconds": {
            horizon_str: round(sum(values) / len(values), 4)
            for horizon_str, values in by_horizon.items()
            if values
        },
    }
    return summary
