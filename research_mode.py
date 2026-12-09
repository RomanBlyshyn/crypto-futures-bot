"""Research Mode orchestrator for the Market Research Engine (MRE) v1.0, 2026-08-10
ТЗ section 11: "Демо переходить у режим лабораторії... Кожен Snapshot стає
навчальним прикладом... через 5/15/30/60 хв бот автоматично перевіряє що сталося
після цього стану. Навіть якщо жодної угоди не було."

This module is the glue between research_snapshot.py (state capture + event
tags) and research_knowledge.py (pattern storage). It is called once per scan
cycle from main.py, additively, alongside the existing FinalScore/demo pipeline
- it does not read or change any trade-opening decision. See config.py's MRE
comment block for what's intentionally out of scope (funding/OI/dominance).

Design: since this bot has no async task scheduler, "check back in 5/15/30/60
minutes" is implemented as a pending-observation queue resolved on a pull basis -
every call to `observe_cycle` first resolves whatever pending checks are now due
(using the current cycle's own price data), then enqueues new pending checks for
whatever's in front of it this cycle. A pending check that stays unresolved for
too long (the symbol dropped out of the scanned set) expires silently rather than
recording a fabricated outcome - see EXPIRY_GRACE_MINUTES.

The recorded "outcome" is a directional proxy, not a real P&L simulation: for a
LONG-tagged observation, price ending higher than the reference price is a "win";
for SHORT, price ending lower is a "win". This deliberately does not replay
demo_trade_manager.py's fee/leverage/TP-ladder math - it is testing "did this
state predict the right direction", the causal-chain question spec section 4
actually asks, not "would a real trade have profited".
"""

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import coin_memory
import research_knowledge
import research_snapshot
from config import RESEARCH_FOLLOWUP_HORIZONS_MINUTES

RESEARCH_DIR = "research"
PENDING_FILE = os.path.join(RESEARCH_DIR, "pending_observations.json")
PENDING_MAX = 2000  # bounded queue - oldest dropped once full, see _enqueue
SHADOW_FILE = os.path.join(RESEARCH_DIR, "shadow_decisions.json")
SHADOW_MAX = 5000  # bounded log - oldest dropped once full

BREAKEVEN_BAND_PCT = 0.05  # |move_pct| below this counts as breakeven, not win/loss
EXPIRY_GRACE_MINUTES = 120  # give up on a pending horizon this long past its due time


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
    os.makedirs(RESEARCH_DIR, exist_ok=True)


def _load_pending() -> List[Dict[str, Any]]:
    _ensure_dir()
    if not os.path.exists(PENDING_FILE):
        return []
    try:
        with open(PENDING_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _save_pending(pending: List[Dict[str, Any]]) -> None:
    _ensure_dir()
    with open(PENDING_FILE, "w", encoding="utf-8") as f:
        json.dump(pending, f, indent=2, ensure_ascii=False)


def _load_shadow() -> List[Dict[str, Any]]:
    _ensure_dir()
    if not os.path.exists(SHADOW_FILE):
        return []
    try:
        with open(SHADOW_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _save_shadow(shadow: List[Dict[str, Any]]) -> None:
    _ensure_dir()
    with open(SHADOW_FILE, "w", encoding="utf-8") as f:
        json.dump(shadow, f, indent=2, ensure_ascii=False)


def final_score_decision(final_score: Optional[float], tier1: Optional[float], tier2: Optional[float], tier3: Optional[float]) -> str:
    """Labels what the existing FinalScore/tier pipeline would have done with
    this score, purely for the shadow comparison log below - never fed back
    into the real tier dispatch in main.py."""
    if final_score is None or tier1 is None or tier2 is None or tier3 is None:
        return "unknown"
    if final_score >= tier1:
        return "tier1"
    if final_score >= tier2:
        return "tier2"
    if final_score >= tier3:
        return "tier3"
    return "none"


def _signal_reason_tags(reason: Optional[str]) -> List[str]:
    """Only the fixed, known strategy-indicator vocabulary (coin_memory.KNOWN_
    INDICATORS) - keeps pattern signatures from absorbing free-form strings like
    'AI review adj -1', the exact growth problem coin_memory.py's own KNOWN_
    INDICATORS comment describes."""
    if not reason:
        return []
    tokens = {t.strip() for t in str(reason).split(",")}
    return sorted(tokens & set(coin_memory.KNOWN_INDICATORS))


def build_pattern_tags(coin: Dict[str, Any], events: List[str]) -> List[str]:
    tags = set(events) | set(_signal_reason_tags(coin.get("reason")))
    regime = coin.get("market_regime")
    if regime:
        tags.add(f"regime_{str(regime).lower()}")
    return sorted(tags)


def _build_pending_item(
    symbol: str,
    tags: List[str],
    direction: str,
    reference_price: float,
    final_score_decision_label: str = "unknown",
    research_eval: Optional[Dict[str, Any]] = None,
    rejection_category: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "symbol": symbol,
        "tags": tags,
        "direction": direction,
        "reference_price": reference_price,
        "created_at": _now_iso(),
        "pending_horizons": list(RESEARCH_FOLLOWUP_HORIZONS_MINUTES),
        "final_score_decision": final_score_decision_label,
        "research_allow": bool((research_eval or {}).get("allow")),
        "research_matched_pattern": (research_eval or {}).get("best_match", {}).get("pattern_key") if (research_eval or {}).get("best_match") else None,
        "rejection_category": rejection_category,
    }


def _enqueue_observation(
    symbol: str,
    tags: List[str],
    direction: str,
    reference_price: float,
    final_score_decision_label: str = "unknown",
    research_eval: Optional[Dict[str, Any]] = None,
    rejection_category: Optional[str] = None,
    pending_batch: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """Builds one pending item. If `pending_batch` is given, appends to it
    in-memory (no I/O) - the caller (observe_cycle) is responsible for a single
    load+save of the whole batch. Otherwise (standalone call, e.g. direct tests)
    does its own immediate load+append+save, exactly as before. See this
    module's 2026-08-11 hot-fix note in research_knowledge._record_single's
    docstring for why batching matters here."""
    item = _build_pending_item(
        symbol, tags, direction, reference_price,
        final_score_decision_label, research_eval, rejection_category,
    )
    if pending_batch is not None:
        pending_batch.append(item)
        return
    pending = _load_pending()
    pending.append(item)
    del pending[:-PENDING_MAX]
    _save_pending(pending)


def observe_snapshot(
    coin: Dict[str, Any],
    tier1_threshold: Optional[float] = None,
    tier2_threshold: Optional[float] = None,
    tier3_threshold: Optional[float] = None,
    pending_batch: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Snapshot + Event Detect + enqueue one symbol - spec sections 2/3/11. Called
    for every already-scanned candidate this cycle (see research_mode.py's
    module docstring for why this isn't the full exchange-wide symbol universe).

    `tier*_threshold` are optional and purely for the shadow comparison log
    (spec section 15 / user review: run Research in parallel with FinalScore
    and compare before ever letting it gate anything) - passing them changes
    nothing about what gets enqueued or how it resolves.

    2026-08-10 "missed opportunities" addendum (user review point #6): `coin`
    may now carry signal="WAIT" (scanner.py's research_hook keeps what the
    strategy actually computed instead of discarding it). A WAIT coin has no
    real direction to test, so it's enqueued as BOTH a hypothetical LONG and a
    hypothetical SHORT observation, tagged rejection_category="REJECTED_BY_
    SCANNER" - this is exactly the "old pipeline never even considered this"
    case scored_coins alone could never surface, since scan() never returns
    WAIT symbols to the tier dispatch."""
    symbol = coin.get("symbol")
    snapshot = research_snapshot.build_symbol_snapshot(coin)
    history = research_snapshot.load_history(symbol)
    events = research_snapshot.detect_events(snapshot, history)
    research_snapshot.record_snapshot(symbol, snapshot)

    direction = str(coin.get("signal") or "").upper()
    tags = build_pattern_tags(coin, events)
    decision_label = final_score_decision(coin.get("final_score"), tier1_threshold, tier2_threshold, tier3_threshold)

    if not (tags and snapshot.get("price")):
        return {"symbol": symbol, "events": events, "tags": tags, "direction": direction, "final_score_decision": decision_label}

    if direction in ("LONG", "SHORT"):
        rejection_category = "REJECTED_BY_TIER" if decision_label in ("tier3", "none") else None
        research_eval = research_knowledge.evaluate_candidate(tags, direction)
        _enqueue_observation(
            symbol, tags, direction, float(snapshot["price"]),
            final_score_decision_label=decision_label,
            research_eval=research_eval,
            rejection_category=rejection_category,
            pending_batch=pending_batch,
        )
    elif direction == "WAIT":
        for hypothetical_direction in ("LONG", "SHORT"):
            research_eval = research_knowledge.evaluate_candidate(tags, hypothetical_direction)
            _enqueue_observation(
                symbol, tags, hypothetical_direction, float(snapshot["price"]),
                final_score_decision_label="none",
                research_eval=research_eval,
                rejection_category="REJECTED_BY_SCANNER",
                pending_batch=pending_batch,
            )

    return {"symbol": symbol, "events": events, "tags": tags, "direction": direction, "final_score_decision": decision_label}


def _build_shadow_record(item: Dict[str, Any], horizon_minutes: float, outcome: str, profit_pct: float) -> Dict[str, Any]:
    return {
        "ts": _now_iso(),
        "symbol": item.get("symbol"),
        "tags": item.get("tags"),
        "direction": item.get("direction"),
        "horizon_minutes": horizon_minutes,
        "final_score_decision": item.get("final_score_decision", "unknown"),
        "research_allow": bool(item.get("research_allow")),
        "research_matched_pattern": item.get("research_matched_pattern"),
        "rejection_category": item.get("rejection_category"),
        "outcome": outcome,
        "profit_pct": round(profit_pct, 4),
    }


def _append_shadow_record(item: Dict[str, Any], horizon_minutes: float, outcome: str, profit_pct: float) -> None:
    """Spec section 15 / user review's recommended next step: log what
    FinalScore's tier dispatch would have decided vs what Research's Probability
    Engine would have decided vs the actual forward outcome - side by side,
    resolved from the exact same pending observation, no separate bookkeeping
    to keep in sync. Purely a log; nothing here is read back into any decision.
    Single-record convenience wrapper (own load+save) - resolve_due_observations
    uses the batched path (_save_shadow_batch) instead, see its 2026-08-11
    hot-fix note."""
    shadow = _load_shadow()
    shadow.append(_build_shadow_record(item, horizon_minutes, outcome, profit_pct))
    del shadow[:-SHADOW_MAX]
    _save_shadow(shadow)


def _save_shadow_batch(new_records: List[Dict[str, Any]]) -> None:
    if not new_records:
        return
    shadow = _load_shadow()
    shadow.extend(new_records)
    del shadow[:-SHADOW_MAX]
    _save_shadow(shadow)


def summarize_shadow_log(min_n: int = 8) -> Dict[str, Any]:
    """On-demand comparison report (not wired into anything automatic) - groups
    the shadow log by (would FinalScore have opened, would Research have
    allowed) and reports win rate/PF per combo. Answers exactly the question the
    2026-08-10 user review asked for: does either system's "yes" actually track
    a better forward outcome than the other's, after enough shadow decisions
    have accumulated to mean something."""
    shadow = _load_shadow()
    groups: Dict[tuple, List[Dict[str, Any]]] = {}
    for row in shadow:
        would_open = row.get("final_score_decision") in ("tier1", "tier2")
        key = (would_open, bool(row.get("research_allow")))
        groups.setdefault(key, []).append(row)

    summary = {"total": len(shadow), "groups": {}}
    for (would_open, research_allow), rows in groups.items():
        n = len(rows)
        wins = sum(1 for r in rows if r.get("outcome") == "win")
        gross_win = sum(r["profit_pct"] for r in rows if r.get("outcome") == "win")
        gross_loss = -sum(r["profit_pct"] for r in rows if r.get("outcome") == "loss")
        label = f"FinalScore={'OPEN' if would_open else 'NO'} / Research={'OPEN' if research_allow else 'NO'}"
        summary["groups"][label] = {
            "n": n,
            "reliable": n >= min_n,
            "win_rate": round(wins / n * 100.0, 2) if n else 0.0,
            "profit_factor": round(gross_win / gross_loss, 3) if gross_loss > 0 else (round(gross_win, 3) if gross_win > 0 else 0.0),
        }
    return summary


def summarize_missed_opportunities(min_n: int = 8) -> Dict[str, Any]:
    """2026-08-10 user review point #6/7: "скільки хороших рухів старе ядро
    взагалі не дозволяло нам побачити?" - reads the same shadow log
    summarize_shadow_log does, but categorizes by WHO rejected the trade
    (REJECTED_BY_SCANNER = WAIT, never even signaled; REJECTED_BY_TIER = got a
    signal but the tier gate said no) rather than by the FinalScore/Research
    2x2. "Research would OPEN/WAIT -> actual WIN/LOSS" is computed across the
    whole log, independent of rejection_category, to also show how Research's
    own calls would have fared regardless of why the old pipeline passed.
    Read-only reporting; nothing here feeds back into any decision."""
    shadow = _load_shadow()

    def _is_win(row):
        return row.get("outcome") == "win"

    missed_by_scanner = sum(1 for r in shadow if r.get("rejection_category") == "REJECTED_BY_SCANNER" and _is_win(r))
    missed_by_tier = sum(1 for r in shadow if r.get("rejection_category") == "REJECTED_BY_TIER" and _is_win(r))
    missed_by_research = sum(
        1 for r in shadow
        if r.get("final_score_decision") in ("tier1", "tier2") and not r.get("research_allow") and _is_win(r)
    )

    research_open_win = sum(1 for r in shadow if r.get("research_allow") and _is_win(r))
    research_open_loss = sum(1 for r in shadow if r.get("research_allow") and r.get("outcome") == "loss")
    research_wait_win = sum(1 for r in shadow if not r.get("research_allow") and _is_win(r))
    research_wait_loss = sum(1 for r in shadow if not r.get("research_allow") and r.get("outcome") == "loss")

    return {
        "total_shadow_rows": len(shadow),
        "reliable": len(shadow) >= min_n,
        "missed_opportunities": missed_by_scanner + missed_by_tier,
        "missed_profitable_moves": missed_by_scanner + missed_by_tier,
        "missed_by_scanner": missed_by_scanner,
        "missed_by_tier": missed_by_tier,
        "missed_by_research": missed_by_research,
        "research_would_open_actual_win": research_open_win,
        "research_would_open_actual_loss": research_open_loss,
        "research_would_wait_actual_win": research_wait_win,
        "research_would_wait_actual_loss": research_wait_loss,
    }


def resolve_due_observations(price_lookup: Dict[str, float], now: Optional[datetime] = None) -> Dict[str, int]:
    """Spec section 11's "через 5/15/30/60 хв перевіряє що сталося" - resolves
    every pending horizon whose due time has passed and a current price is
    available in `price_lookup` (normally: {c['symbol']: c['price'] for c in
    coins} from this cycle's scan). Horizons that go unresolved for too long
    (EXPIRY_GRACE_MINUTES past due) are dropped without recording anything."""
    now = now or _now()
    pending = _load_pending()
    resolved = 0
    expired = 0
    still_pending: List[Dict[str, Any]] = []
    # 2026-08-11 hot-fix: a single cycle can resolve hundreds of horizons at
    # once (every WAIT-driven missed-opportunity observation from the previous
    # cycle becomes due together) - batching these into one knowledge-base save
    # and one shadow-log save instead of one round-trip per horizon is what
    # keeps this from stalling the whole bot loop (see research_knowledge.
    # _record_single's docstring).
    kb_batch: List[Dict[str, Any]] = []
    shadow_batch: List[Dict[str, Any]] = []

    for item in pending:
        created_at = _parse_iso(item.get("created_at"))
        symbol = item.get("symbol")
        remaining_horizons = []
        if created_at is None:
            still_pending.append(item)
            continue
        elapsed_minutes = (now - created_at).total_seconds() / 60.0

        for horizon in item.get("pending_horizons", []):
            if elapsed_minutes < horizon:
                remaining_horizons.append(horizon)
                continue

            current_price = price_lookup.get(symbol)
            if current_price is None:
                if elapsed_minutes >= horizon + EXPIRY_GRACE_MINUTES:
                    expired += 1
                    continue  # drop this horizon silently - no price, no fabricated outcome
                remaining_horizons.append(horizon)
                continue

            reference_price = float(item["reference_price"])
            move_pct = (current_price - reference_price) / reference_price * 100.0 if reference_price else 0.0
            direction = item["direction"]
            signed_move = move_pct if direction == "LONG" else -move_pct

            if abs(signed_move) < BREAKEVEN_BAND_PCT:
                outcome = "breakeven"
            elif signed_move > 0:
                outcome = "win"
            else:
                outcome = "loss"

            kb_batch.append({
                "tags": item["tags"],
                "direction": direction,
                "outcome": outcome,
                "profit_pct": signed_move,
                "move_pct": abs(move_pct),
                "delay_seconds": elapsed_minutes * 60.0,
            })
            shadow_batch.append(_build_shadow_record(item, horizon, outcome, signed_move))
            resolved += 1

        if remaining_horizons:
            item["pending_horizons"] = remaining_horizons
            still_pending.append(item)
        # else: every horizon resolved or expired - drop the item entirely

    research_knowledge.record_observations_batch(kb_batch)
    _save_shadow_batch(shadow_batch)
    _save_pending(still_pending)
    return {"resolved": resolved, "expired": expired, "still_pending": len(still_pending)}


def observe_cycle(
    coins: List[Dict[str, Any]],
    tier1_threshold: Optional[float] = None,
    tier2_threshold: Optional[float] = None,
    tier3_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """One call per scan cycle from main.py - resolves whatever's due using this
    cycle's own prices, then snapshots/enqueues every candidate passed in.
    `tier*_threshold` are optional, purely for the shadow comparison log (see
    observe_snapshot's docstring) - omitting them just labels every decision
    "unknown" in the shadow log without changing any other behavior."""
    price_lookup = {c.get("symbol"): c.get("price") for c in coins if c.get("symbol") and c.get("price") is not None}
    resolution = resolve_due_observations(price_lookup)

    # 2026-08-11 hot-fix: one shared in-memory batch for the whole cycle's new
    # pending items instead of a load+save per symbol/direction - see
    # _enqueue_observation's docstring.
    pending_batch: List[Dict[str, Any]] = []
    observed = []
    for coin in coins:
        if coin.get("symbol"):
            observed.append(observe_snapshot(coin, tier1_threshold, tier2_threshold, tier3_threshold, pending_batch=pending_batch))

    if pending_batch:
        pending = _load_pending()
        pending.extend(pending_batch)
        del pending[:-PENDING_MAX]
        _save_pending(pending)

    return {
        "resolved": resolution["resolved"],
        "expired": resolution["expired"],
        "still_pending": len(_load_pending()),
        "observed_this_cycle": len(observed),
    }
