"""Passive BTC/ETH correlation observer (2026-08-19 follow-up).

After a 10/10 SHORT x TREND_DOWN sl_hit cluster (2026-08-19, 7 of 10 within a
24-minute window) coincided with a sharp BTC rally (+5.5% in 2h, steepest
15:00-15:40 UTC - exactly the cluster window), a one-off historical snapshot
(correlation_engine.py's analysis script, 342 symbols x 249 hourly candles)
found those SPECIFIC 10 symbols had LOW average correlation to BTC (0.04-0.35)
over the prior ~10 days - contradicting "these coins just follow BTC" as a
simple, stable, tradeable fact. The user's own call: stop building a fancier
one-off analysis on top of that single contradiction, just keep observing
over time and see whether correlation is a stable per-symbol property or a
one-off artifact of that specific spike.

This module re-runs correlation_engine's analysis periodically (throttled by
BTC_CORRELATION_OBSERVER_INTERVAL_HOURS - a full klines refetch per symbol is
too expensive to repeat every scan cycle) against whatever symbols the
current cycle actually looked at, and APPENDS a timestamped row per symbol to
a growing history file - never overwrites, so many independent snapshots
across different market conditions accumulate and can later be compared
(e.g. "did XRP's correlation stay ~0.8 every time, or does it swing wildly").

Purely observational - never touches a trade decision, same discipline as
setup_disagreement_observer.py/research_mode.py this session.
"""

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import correlation_engine as ce
from config import CANDLE_LIMIT, TIMEFRAME

RESEARCH_DIR = "research"
HISTORY_FILE = os.path.join(RESEARCH_DIR, "btc_eth_correlation_history.json")
STATE_FILE = os.path.join(RESEARCH_DIR, "btc_eth_correlation_observer_state.json")
HISTORY_MAX = 20000

REFERENCE_SYMBOLS = ("BTC-USDT", "ETH-USDT")


def _now() -> datetime:
    return datetime.utcnow()


def _now_iso() -> str:
    return _now().replace(microsecond=0).isoformat() + "Z"


def _parse_iso(ts: Any) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(str(ts).replace("Z", ""))
    except Exception:
        return None


def _ensure_dir() -> None:
    os.makedirs(RESEARCH_DIR, exist_ok=True)


def _load_state() -> Dict[str, Any]:
    _ensure_dir()
    if not os.path.exists(STATE_FILE):
        return {}
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _save_state(state: Dict[str, Any]) -> None:
    _ensure_dir()
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


def _load_history() -> List[Dict[str, Any]]:
    _ensure_dir()
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _save_history(history: List[Dict[str, Any]]) -> None:
    _ensure_dir()
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)


def _fetch_closes_by_time(symbol: str, exchange_client) -> Optional[Dict[int, float]]:
    """client.get_klines already returns ascending, fully-closed candles (see
    bingx.py's own fix) - this just keys them by time so different symbols'
    series can be aligned even if one has a shorter listing history/gaps."""
    try:
        candles = exchange_client.get_klines(symbol, TIMEFRAME, CANDLE_LIMIT)
    except Exception:
        return None
    if not candles:
        return None
    out: Dict[int, float] = {}
    for c in candles:
        t = c.get("time")
        close = c.get("close")
        if t is None or close is None:
            continue
        try:
            out[int(t)] = float(close)
        except (TypeError, ValueError):
            continue
    return out or None


def _aligned(a: Dict[int, float], b: Dict[int, float]) -> tuple:
    common = sorted(set(a.keys()) & set(b.keys()))
    return [a[t] for t in common], [b[t] for t in common]


def should_run(interval_hours: float, now: Optional[datetime] = None) -> bool:
    now = now or _now()
    state = _load_state()
    last_run = _parse_iso(state.get("last_run_at"))
    if last_run is None:
        return True
    return (now - last_run).total_seconds() >= interval_hours * 3600.0


def run_observation_cycle(
    symbols: List[str], exchange_client, interval_hours: float, now: Optional[datetime] = None,
) -> Optional[Dict[str, Any]]:
    """One throttled pass: skip entirely (return None) if the interval hasn't
    elapsed since the last run - the expensive part (one klines fetch per
    symbol) only happens when it actually runs. Never raises; a fetch/compute
    failure for one symbol just skips that symbol."""
    now = now or _now()
    if not should_run(interval_hours, now):
        return None

    btc_map = _fetch_closes_by_time("BTC-USDT", exchange_client)
    eth_map = _fetch_closes_by_time("ETH-USDT", exchange_client)
    if not btc_map or not eth_map:
        return None

    timestamp = now.replace(microsecond=0).isoformat() + "Z"
    new_rows: List[Dict[str, Any]] = []
    seen = set()
    for symbol in symbols:
        if not symbol or symbol in REFERENCE_SYMBOLS or symbol in seen:
            continue
        seen.add(symbol)

        sym_map = _fetch_closes_by_time(symbol, exchange_client)
        if not sym_map:
            continue

        sym_btc_closes, btc_closes = _aligned(sym_map, btc_map)
        sym_eth_closes, eth_closes = _aligned(sym_map, eth_map)
        if len(sym_btc_closes) < 15 or len(sym_eth_closes) < 15:
            continue

        try:
            report = ce.analyze_symbol_correlation(symbol, sym_btc_closes, btc_closes, eth_closes)
            eth_returns_sym = ce.compute_returns(sym_eth_closes)
            eth_returns_ref = ce.compute_returns(eth_closes)
            corr_eth = ce.pearson_correlation(eth_returns_sym, eth_returns_ref)
            beta_eth = ce.compute_beta(eth_returns_sym, eth_returns_ref)
            report["corr_eth"] = round(corr_eth, 4) if corr_eth is not None else None
            report["beta_eth"] = round(beta_eth, 4) if beta_eth is not None else None
            report["classification_eth"] = ce.classify_correlation(corr_eth)
        except Exception:
            continue

        report["timestamp"] = timestamp
        new_rows.append(report)

    if not new_rows:
        return None

    history = _load_history()
    history.extend(new_rows)
    del history[:-HISTORY_MAX]
    _save_history(history)
    _save_state({"last_run_at": timestamp})

    return {"timestamp": timestamp, "observed": len(new_rows)}


def summarize_symbol_history(symbol: str, min_n: int = 2) -> Optional[Dict[str, Any]]:
    """On-demand report (not wired into anything automatic) - mean/min/max
    corr_btc across every independent observation of `symbol` so far, to
    answer "is this a stable property or did it only show up once." Read
    this manually once enough snapshots have accumulated."""
    history = _load_history()
    rows = [r for r in history if r.get("symbol") == symbol and r.get("corr_btc") is not None]
    if len(rows) < min_n:
        return None

    corrs = [r["corr_btc"] for r in rows]
    return {
        "symbol": symbol,
        "n_observations": len(rows),
        "mean_corr_btc": round(sum(corrs) / len(corrs), 4),
        "min_corr_btc": round(min(corrs), 4),
        "max_corr_btc": round(max(corrs), 4),
        "first_seen": rows[0].get("timestamp"),
        "last_seen": rows[-1].get("timestamp"),
    }
