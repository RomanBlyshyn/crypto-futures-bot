"""Passive DISAGREE observation collector (2026-08-15, ТЗ v1 follow-up).

After the retrospective audit (72 closed demo trades replayed through
detect_setup on real historical klines) found "setup found" alone doesn't
separate winners from losers, but "Setup Engine independently found a setup
in the OPPOSITE direction from what the old core traded" was a much sharper
signal (12/72 cases, 11 losses - 91.7%), the user's explicit instruction was:
collect this passively in live/demo for 100-200 more observations before
ever gating anything on it. This module is exactly that collector - it NEVER
skips, blocks, or modifies a trade decision; it only watches and records.

Reuses research_mode.py's pending-observation / pull-resolve pattern (spec
section 11: "через 5/15/30/60 хв перевіряє що сталося") rather than
reinventing it, but tracks continuous MFE/MAE in R-multiples off the
detected setup's own risk (entry-sl), not just a single win/loss/breakeven
label at each horizon - the retrospective report specifically asked for
MFE/MAE at each checkpoint, not a binary outcome.

Fetches its own klines (mirrors scanner.gather_coin_analysis's exact
client.get_klines + calculate() call) rather than threading `df` through
scan()/scan_symbol()'s existing research_hook plumbing - the existing hook
never carried df (the Research Engine only ever needed scalar snapshot
fields), and extending its signature would be a much larger, riskier change
to a live, working code path for a feature this ТЗ has not earned trust for
yet. The extra fetch is bounded to whatever `coins` the caller passes
(scored_coins + wait_coins, not the whole scanned universe) - the same
per-symbol cost gather_coin_analysis already pays once per cycle, paid
again here for a smaller pool.

Controlled by SETUP_DISAGREEMENT_OBSERVER_ENABLED - same instant-kill-switch
pattern as RESEARCH_MODE_ENABLED.
"""

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import setup_engine
from config import CANDLE_LIMIT, RESEARCH_FOLLOWUP_HORIZONS_MINUTES, TIMEFRAME

RESEARCH_DIR = "research"
PENDING_FILE = os.path.join(RESEARCH_DIR, "setup_disagreement_pending.json")
LOG_FILE = os.path.join(RESEARCH_DIR, "setup_disagreement_log.json")
PENDING_MAX = 500
LOG_MAX = 2000
EXPIRY_GRACE_MINUTES = 120

# Only these 6 (old_direction, setup_direction) pairs are recorded - matches
# the user's own matrix exactly. old_direction=WAIT (old core saw no signal
# at all) x a real setup direction is exactly the "old pipeline never even
# considered this" case the existing Research Engine's REJECTED_BY_SCANNER
# category already tracks for FinalScore - this is that same idea, for
# structure instead of score.
MATRIX_KEYS = {
    ("LONG", "LONG"): "OLD_LONG_SETUP_LONG",
    ("SHORT", "SHORT"): "OLD_SHORT_SETUP_SHORT",
    ("LONG", "SHORT"): "OLD_LONG_SETUP_SHORT",
    ("SHORT", "LONG"): "OLD_SHORT_SETUP_LONG",
    ("WAIT", "LONG"): "OLD_WAIT_SETUP_LONG",
    ("WAIT", "SHORT"): "OLD_WAIT_SETUP_SHORT",
}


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


def _load_list(path: str) -> List[Dict[str, Any]]:
    _ensure_dir()
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _save_list(path: str, data: List[Dict[str, Any]]) -> None:
    _ensure_dir()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _load_pending() -> List[Dict[str, Any]]:
    return _load_list(PENDING_FILE)


def _save_pending(pending: List[Dict[str, Any]]) -> None:
    _save_list(PENDING_FILE, pending)


def _load_log() -> List[Dict[str, Any]]:
    return _load_list(LOG_FILE)


def _save_log(log: List[Dict[str, Any]]) -> None:
    _save_list(LOG_FILE, log)


def classify_matrix(old_direction: Optional[str], setup_direction: Optional[str]) -> Optional[str]:
    """None for any combo not in the 6-row matrix (e.g. setup_direction is
    None - the Setup Engine found nothing to say, not interesting to log
    here; the retrospective report's NO_SETUP bucket already covers that
    case in bulk)."""
    key = (str(old_direction or "").upper(), str(setup_direction or "").upper())
    return MATRIX_KEYS.get(key)


def observe(
    symbol: str,
    old_direction: Optional[str],
    df,
    entry_price: float,
    atr: Optional[float] = None,
    volume_ratio: Optional[float] = None,
    pending_batch: Optional[List[Dict[str, Any]]] = None,
    setup_cache: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Runs the Setup Engine against `df`; enqueues a pending forward-tracking
    observation only when it finds a setup AND that combo is one of the 6
    matrix rows. Returns the enqueued item, or None (nothing recorded).

    2026-08-28: `setup_cache`, when passed, records the raw detect_setup result
    (including None - a definitive "no setup found" hit) for `symbol` regardless
    of whether it's one of the 6 logged matrix rows. This lets the confluence
    gate (main._coin_passes_confluence_gate / demo_engine._setup_engine_confirms)
    reuse this same per-cycle detect_setup call instead of paying for a second
    klines fetch - see CONFLUENCE_GATE_ENABLED in config.py."""
    try:
        setup = setup_engine.detect_setup(df, entry=entry_price, atr=atr, volume_ratio=volume_ratio)
    except Exception:
        setup = None
        if setup_cache is not None:
            setup_cache[symbol] = None
        return None
    if setup_cache is not None:
        setup_cache[symbol] = setup
    if setup is None:
        return None

    matrix_key = classify_matrix(old_direction, setup["direction"])
    if matrix_key is None:
        return None

    item = {
        "symbol": symbol,
        "old_direction": str(old_direction or "").upper(),
        "setup": setup,
        "matrix_key": matrix_key,
        "reference_price": float(entry_price),
        "extreme_high": float(entry_price),
        "extreme_low": float(entry_price),
        "created_at": _now_iso(),
        "pending_horizons": list(RESEARCH_FOLLOWUP_HORIZONS_MINUTES),
    }
    if pending_batch is not None:
        pending_batch.append(item)
    else:
        pending = _load_pending()
        pending.append(item)
        del pending[:-PENDING_MAX]
        _save_pending(pending)
    return item


def resolve_due(price_lookup: Dict[str, float], now: Optional[datetime] = None) -> Dict[str, int]:
    """Updates running extreme_high/extreme_low for every pending item on
    EVERY call (not only when a horizon is due) so MFE/MAE reflects the
    whole path since entry, not just the price at the exact due instant.
    Once a horizon's due time passes, snapshots MFE_R/MAE_R-so-far (off the
    setup's own risk = |entry-sl|) into the permanent log and drops that
    horizon. A horizon that stays unresolved (symbol not in price_lookup)
    past EXPIRY_GRACE_MINUTES is dropped silently, same as research_mode.py."""
    now = now or _now()
    pending = _load_pending()
    resolved = expired = 0
    still_pending: List[Dict[str, Any]] = []
    log_batch: List[Dict[str, Any]] = []

    for item in pending:
        symbol = item.get("symbol")
        current_price = price_lookup.get(symbol)
        if current_price is not None:
            item["extreme_high"] = max(item["extreme_high"], current_price)
            item["extreme_low"] = min(item["extreme_low"], current_price)

        created_at = _parse_iso(item.get("created_at"))
        if created_at is None:
            still_pending.append(item)
            continue
        elapsed_minutes = (now - created_at).total_seconds() / 60.0

        remaining_horizons = []
        for horizon in item.get("pending_horizons", []):
            if elapsed_minutes < horizon:
                remaining_horizons.append(horizon)
                continue
            if current_price is None:
                if elapsed_minutes >= horizon + EXPIRY_GRACE_MINUTES:
                    expired += 1
                    continue
                remaining_horizons.append(horizon)
                continue

            setup = item["setup"]
            direction = setup["direction"]
            entry = item["reference_price"]
            sl = setup.get("sl")
            risk = abs(entry - sl) if sl else None

            mfe_R = mae_R = None
            if risk and risk > 0:
                if direction == "LONG":
                    mfe_R = (item["extreme_high"] - entry) / risk
                    mae_R = (entry - item["extreme_low"]) / risk
                else:
                    mfe_R = (entry - item["extreme_low"]) / risk
                    mae_R = (item["extreme_high"] - entry) / risk

            log_batch.append({
                "ts": _now_iso(),
                "symbol": symbol,
                "old_direction": item.get("old_direction"),
                "setup": setup["setup"],
                "matrix_key": item.get("matrix_key"),
                "horizon_minutes": horizon,
                "reference_price": entry,
                "current_price": current_price,
                "mfe_R": round(mfe_R, 3) if mfe_R is not None else None,
                "mae_R": round(mae_R, 3) if mae_R is not None else None,
            })
            resolved += 1

        if remaining_horizons:
            item["pending_horizons"] = remaining_horizons
            still_pending.append(item)
        # else: every horizon resolved or expired - drop the item entirely

    if log_batch:
        log = _load_log()
        log.extend(log_batch)
        del log[:-LOG_MAX]
        _save_log(log)
    _save_pending(still_pending)
    return {"resolved": resolved, "expired": expired, "still_pending": len(still_pending)}


def _fetch_df(symbol: str, exchange_client) -> Optional[Any]:
    """Mirrors scanner.gather_coin_analysis's own klines fetch + calculate()
    call exactly, so the df shape/columns match what setup_engine expects."""
    import scanner  # deferred - see module docstring on why this isn't a top-level import

    try:
        candles = exchange_client.get_klines(symbol, TIMEFRAME, CANDLE_LIMIT)
    except Exception:
        return None
    if not candles or len(candles) < 40:
        return None
    try:
        return scanner.calculate(candles)
    except Exception:
        return None


def observe_cycle(coins: List[Dict[str, Any]], exchange_client) -> Dict[str, Any]:
    """One call per scan cycle - resolves whatever's due using this cycle's
    own coin prices, then fetches a fresh df and observes each coin with a
    real entry price. Never raises - a fetch/detect failure for one symbol
    just skips that symbol, same defensive style as the rest of main.py's
    per-cycle helpers.

    2026-08-28: also returns "setups" - a symbol -> detect_setup result (or
    None) cache for this cycle, so the confluence gate (main.py's dispatch
    loop) can reuse this same klines fetch + detect_setup call instead of a
    second one per candidate. See observe()'s setup_cache param."""
    price_lookup = {c.get("symbol"): c.get("entry") for c in coins if c.get("symbol") and c.get("entry")}
    resolution = resolve_due(price_lookup)

    pending_batch: List[Dict[str, Any]] = []
    setup_cache: Dict[str, Any] = {}
    observed = 0
    for coin in coins:
        symbol = coin.get("symbol")
        entry = coin.get("entry")
        if not symbol or not entry:
            continue
        df = _fetch_df(symbol, exchange_client)
        if df is None:
            continue
        direction = str(coin.get("signal") or "WAIT").upper()
        atr_percent = coin.get("atr")
        atr_abs = (float(atr_percent) / 100.0 * float(entry)) if atr_percent else None
        item = observe(
            symbol, direction, df, float(entry),
            atr=atr_abs, volume_ratio=coin.get("volume_ratio"),
            pending_batch=pending_batch,
            setup_cache=setup_cache,
        )
        if item:
            observed += 1

    if pending_batch:
        pending = _load_pending()
        pending.extend(pending_batch)
        del pending[:-PENDING_MAX]
        _save_pending(pending)

    return {**resolution, "observed_this_cycle": observed, "setups": setup_cache}


def summarize_matrix(min_n: int = 8) -> Dict[str, Any]:
    """On-demand report (not wired into anything automatic) - win rate/PF
    per matrix row, resolved at the LONGEST available horizon per
    observation (60m) so each row is judged on the same time basis. Read
    this manually once enough observations exist; nothing here feeds back
    into any decision."""
    log = _load_log()
    by_key: Dict[str, Dict[str, Any]] = {}
    longest_horizon = max(RESEARCH_FOLLOWUP_HORIZONS_MINUTES) if RESEARCH_FOLLOWUP_HORIZONS_MINUTES else 60
    for row in log:
        if row.get("horizon_minutes") != longest_horizon:
            continue
        key = row.get("matrix_key")
        if not key:
            continue
        bucket = by_key.setdefault(key, {"n": 0, "wins": 0, "mfe_sum": 0.0, "mae_sum": 0.0})
        bucket["n"] += 1
        mfe = row.get("mfe_R") or 0.0
        mae = row.get("mae_R") or 0.0
        bucket["mfe_sum"] += mfe
        bucket["mae_sum"] += mae
        if mfe > mae:
            bucket["wins"] += 1

    summary = {}
    for key, b in by_key.items():
        n = b["n"]
        summary[key] = {
            "n": n,
            "reliable": n >= min_n,
            "win_rate": round(b["wins"] / n * 100.0, 2) if n else 0.0,
            "avg_mfe_R": round(b["mfe_sum"] / n, 3) if n else 0.0,
            "avg_mae_R": round(b["mae_sum"] / n, 3) if n else 0.0,
        }
    return summary
