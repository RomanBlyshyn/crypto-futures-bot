"""Snapshot Engine + Event Detector for the Market Research Engine (MRE) v1.0,
2026-08-10 ТЗ sections 1-3.

Scope note (see config.py's MRE comment block for the full rationale): this
module captures per-symbol snapshots from data the live scan pipeline already
computes (scanner.gather_coin_analysis / scan_symbol output) - no extra API
calls beyond the two market-proxy fetches (BTC-USDT/ETH-USDT). It deliberately
does NOT snapshot the entire ~500-symbol tradeable universe every cycle - that
would multiply the exchange API call volume the live trading loop depends on,
which is not an acceptable risk on a real-money bot's shared rate limit. The
"Candidate Generator" (spec section 1) is, practically, whatever set of symbols
the caller passes in (already-scanned coins this cycle + any symbol with an open
position) - not a separate re-implementation of scanner.py's filtering.

Event Detector (spec section 3) is limited to what's actually measurable with
data this codebase has: price-move buckets, a volume spike, and the
breakout/fake-breakout booleans gather_coin_analysis/build_snapshot_metrics
already compute. Funding-flip/OI-explosion/long-short-squeeze/liquidation-sweep
events are NOT implemented - bingx.py has no funding-rate, open-interest, or
liquidation endpoint wired up, and there is no dominance/TOTAL3 feed anywhere in
this codebase. Faking those numbers would be worse than omitting them.
"""

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

from config import (
    RESEARCH_EVENT_MOVE_LOOKBACK_MINUTES,
    RESEARCH_EVENT_MOVE_PCT_LARGE,
    RESEARCH_EVENT_MOVE_PCT_MEDIUM,
    RESEARCH_EVENT_MOVE_PCT_SMALL,
    RESEARCH_EVENT_VOLUME_SPIKE_RATIO,
)

RESEARCH_DIR = "research"
SNAPSHOT_DIR = os.path.join(RESEARCH_DIR, "snapshots")
SNAPSHOT_HISTORY_MAX = 400  # ~33h of history at the 5min default cadence

MARKET_PROXY_SYMBOLS = ("BTC-USDT", "ETH-USDT")


def _now() -> datetime:
    return datetime.utcnow()


def _now_iso() -> str:
    return _now().replace(microsecond=0).isoformat() + "Z"


def _parse_iso(ts: str) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(str(ts).replace("Z", ""))
    except Exception:
        return None


def _ensure_dir() -> None:
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)


def _safe_symbol_filename(symbol: str) -> str:
    return "".join(c for c in str(symbol) if c.isalnum() or c in ("-", "_"))


def _snapshot_path(symbol: str) -> str:
    return os.path.join(SNAPSHOT_DIR, f"{_safe_symbol_filename(symbol)}.json")


def load_history(symbol: str) -> List[Dict[str, Any]]:
    path = _snapshot_path(symbol)
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _save_history(symbol: str, history: List[Dict[str, Any]]) -> None:
    _ensure_dir()
    with open(_snapshot_path(symbol), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)


def build_symbol_snapshot(coin: Dict[str, Any]) -> Dict[str, Any]:
    """Extract a compact snapshot from an already-computed coin dict (whatever
    scanner.scan_symbol/gather_coin_analysis produced this cycle) - no network
    call of its own."""
    return {
        "ts": _now_iso(),
        "symbol": coin.get("symbol"),
        "price": coin.get("price") if coin.get("price") is not None else coin.get("entry"),
        "rsi": coin.get("rsi"),
        "macd_hist": coin.get("macd_hist"),
        "volume_ratio": coin.get("volume_ratio"),
        "atr_percent": coin.get("atr_percent"),
        "ema_trend": coin.get("ema_trend"),
        "market_regime": coin.get("market_regime"),
        "breakout_up": bool(coin.get("breakout_up")),
        "breakout_down": bool(coin.get("breakout_down")),
        "fake_breakout_up": bool(coin.get("fake_breakout_up")),
        "fake_breakout_down": bool(coin.get("fake_breakout_down")),
    }


def capture_market_snapshot(client, exchange_client_module=None) -> Dict[str, Any]:
    """Spec section 2's market-wide snapshot, scoped to BTC/ETH - the only two
    symbols this codebase can treat as universal market proxies without a
    dominance/TOTAL3 feed. `exchange_client_module` is injectable for tests only
    (defaults to the real scanner module)."""
    scanner_mod = exchange_client_module
    if scanner_mod is None:
        import scanner as scanner_mod  # local import - avoids a hard import cycle
        # with scanner.py at module load time; mirrors demo_engine.py's own
        # "import main" pattern for the same reason.

    snapshot: Dict[str, Any] = {"ts": _now_iso()}
    for symbol in MARKET_PROXY_SYMBOLS:
        key = symbol.split("-")[0].lower()
        try:
            _, analysis = scanner_mod.gather_coin_analysis(symbol, exchange_client=client)
        except Exception:
            analysis = None
        if not analysis:
            snapshot[key] = None
            continue
        snapshot[key] = {
            "price": analysis.get("price"),
            "rsi": analysis.get("rsi"),
            "macd_hist": analysis.get("macd_hist"),
            "ema_trend": analysis.get("ema_trend"),
            "volume_ratio": analysis.get("volume_ratio"),
        }
    return snapshot


def record_snapshot(symbol: str, snapshot: Dict[str, Any]) -> List[Dict[str, Any]]:
    history = load_history(symbol)
    history.append(snapshot)
    del history[:-SNAPSHOT_HISTORY_MAX]
    _save_history(symbol, history)
    return history


def _find_baseline(history: List[Dict[str, Any]], lookback_minutes: float, now: Optional[datetime] = None) -> Optional[Dict[str, Any]]:
    """Closest snapshot at or before `lookback_minutes` ago - history is stored
    oldest-first, so scan from the end backwards for the first one old enough."""
    now = now or _now()
    target = now.timestamp() - lookback_minutes * 60.0
    baseline = None
    for entry in reversed(history):
        ts = _parse_iso(entry.get("ts"))
        if ts is None:
            continue
        if ts.timestamp() <= target:
            baseline = entry
            break
    return baseline


def detect_events(snapshot: Dict[str, Any], history: List[Dict[str, Any]]) -> List[str]:
    """Event Detector (spec section 3), limited to price-move buckets, a volume
    spike, and the breakout/fake-breakout flags already in the snapshot - see
    this module's docstring for what's intentionally not implemented."""
    events: List[str] = []

    baseline = _find_baseline(history, RESEARCH_EVENT_MOVE_LOOKBACK_MINUTES)
    price = snapshot.get("price")
    baseline_price = baseline.get("price") if baseline else None
    if price is not None and baseline_price:
        move_pct = (float(price) - float(baseline_price)) / float(baseline_price) * 100.0
        abs_move = abs(move_pct)
        direction = "up" if move_pct > 0 else "down"
        if abs_move >= RESEARCH_EVENT_MOVE_PCT_LARGE:
            events.append(f"move_20pct_{direction}")
        elif abs_move >= RESEARCH_EVENT_MOVE_PCT_MEDIUM:
            events.append(f"move_10pct_{direction}")
        elif abs_move >= RESEARCH_EVENT_MOVE_PCT_SMALL:
            events.append(f"move_5pct_{direction}")

    volume_ratio = snapshot.get("volume_ratio")
    if volume_ratio is not None and float(volume_ratio) >= RESEARCH_EVENT_VOLUME_SPIKE_RATIO:
        events.append("volume_spike")

    for flag, event_name in (
        ("breakout_up", "breakout_up"),
        ("breakout_down", "breakout_down"),
        ("fake_breakout_up", "fake_breakout_up"),
        ("fake_breakout_down", "fake_breakout_down"),
    ):
        if snapshot.get(flag):
            events.append(event_name)

    return events
