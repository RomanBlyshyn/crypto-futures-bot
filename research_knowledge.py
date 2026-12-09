"""Knowledge Base for the Market Research Engine (MRE) v1.0, 2026-08-10 ТЗ.

Replaces "FinalScore = 72, відкриваємо" with "я вже бачив цю ситуацію N разів,
winrate X%, PF Y - тому відкриваю". A pattern is a discretized set of event/state
tags + a direction (LONG/SHORT). Every observation of that pattern (whether a
trade was ever opened or not - see research_mode.py's Research Mode walk) is
recorded here; PF/win_rate/confidence are recomputed from the accumulated
evidence, never hand-set.

Section 15 "Dynamic Knowledge" principle this module enforces end-to-end: no
pattern is manually promoted. `_classify_status` is a pure function of the
pattern's own current numbers, evaluated fresh on every observation - a pattern
that degrades gets demoted automatically, one that recovers gets promoted back,
with no code path that special-cases "it used to be good" once the numbers say
otherwise.

Storage: research/knowledge_base.json, one JSON dict keyed by pattern_key. Small
enough (bounded at RESEARCH_PATTERN_STATS_MAX patterns) to keep as a single file,
unlike coin_memory.py's per-symbol split.
"""

import json
import os
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from config import (
    RESEARCH_DECAY_WEIGHT_7D,
    RESEARCH_DECAY_WEIGHT_30D,
    RESEARCH_DECAY_WEIGHT_90D,
    RESEARCH_DECAY_WEIGHT_OLDER,
    RESEARCH_FAST_KILL_STREAK,
    RESEARCH_FULL_CONFIDENCE_OCCURRENCES,
    RESEARCH_MATURITY_LADDER,
    RESEARCH_MIN_PROFIT_FACTOR,
    RESEARCH_MIN_SIMILARITY_PCT,
    RESEARCH_MIN_WIN_RATE_PCT,
    RESEARCH_PATTERN_STATS_MAX,
    RESEARCH_WATCH_PROFIT_FACTOR,
)

RESEARCH_DIR = "research"
KB_FILE = os.path.join(RESEARCH_DIR, "knowledge_base.json")

OBSERVATIONS_MAX = 300  # bounded rolling window per pattern; lifetime counters
# (occurrences/wins/losses/sum_profit_pct/...) are tracked separately so ranking
# numbers never shrink just because old observations scrolled out of this window.
STATUS_HISTORY_MAX = 20
SELF_CRITIQUE_MAX = 20

# "hypothesis"/"candidate" can never gate a trade regardless of PF (too young to
# trust, see RESEARCH_MATURITY_LADDER); "trusted"/"core" are the two maturity
# rungs eligible to, subject to the PF/winrate gate; "watch"/"disabled" are the
# self-critique demotions of an otherwise-eligible pattern (spec section 13).
STATUSES = ("hypothesis", "candidate", "trusted", "core", "watch", "disabled")
ELIGIBLE_STATUSES = ("trusted", "core")


def _maturity_label(occurrences: int) -> str:
    label = "hypothesis"
    for threshold, name in RESEARCH_MATURITY_LADDER:
        if occurrences >= threshold:
            label = name
    return label


def _now() -> datetime:
    return datetime.utcnow()


def _now_iso() -> str:
    return _now().replace(microsecond=0).isoformat() + "Z"


def _parse_iso(ts: str) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(str(ts).replace("Z", ""))
    except Exception:
        return None


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def build_pattern_key(tags: List[str], direction: str) -> str:
    direction = str(direction or "").upper()
    clean_tags = sorted({str(t).strip() for t in tags if str(t).strip()})
    return f"{direction}|{'+'.join(clean_tags)}"


def _ensure_dir() -> None:
    os.makedirs(RESEARCH_DIR, exist_ok=True)


_KB_CACHE: Dict[str, Any] = {"mtime": None, "data": None}


def _load_kb() -> Dict[str, Any]:
    """2026-08-22: this file has grown to 10MB+ of accumulated research data,
    and evaluate_candidate/find_matches re-loaded (open+json.parse) it from
    scratch for every single candidate coin in a scan cycle - live-confirmed
    via py-spy to fully stall the post-scan pipeline for many minutes once the
    file got big enough (hundreds of full re-parses of an 11MB+ file per
    cycle). Cached by file mtime so repeated calls within one cycle reuse the
    already-parsed dict; any write through _save_kb below updates the cache
    directly so the next read never redundantly re-parses either."""
    _ensure_dir()
    if not os.path.exists(KB_FILE):
        return {}
    try:
        mtime = os.path.getmtime(KB_FILE)
    except OSError:
        mtime = None
    if _KB_CACHE["data"] is not None and mtime is not None and _KB_CACHE["mtime"] == mtime:
        return _KB_CACHE["data"]
    try:
        with open(KB_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        data = data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        data = {}
    _KB_CACHE["data"] = data
    _KB_CACHE["mtime"] = mtime
    return data


def _save_kb(kb: Dict[str, Any]) -> None:
    _ensure_dir()
    with open(KB_FILE, "w", encoding="utf-8") as f:
        json.dump(kb, f, indent=2, ensure_ascii=False)
    _KB_CACHE["data"] = kb
    try:
        _KB_CACHE["mtime"] = os.path.getmtime(KB_FILE)
    except OSError:
        _KB_CACHE["mtime"] = None


def _decay_weight(age_days: float) -> float:
    if age_days <= 7:
        return RESEARCH_DECAY_WEIGHT_7D
    if age_days <= 30:
        return RESEARCH_DECAY_WEIGHT_30D
    if age_days <= 90:
        return RESEARCH_DECAY_WEIGHT_90D
    return RESEARCH_DECAY_WEIGHT_OLDER


def _default_pattern(pattern_key: str, tags: List[str], direction: str) -> Dict[str, Any]:
    now = _now_iso()
    return {
        "pattern_key": pattern_key,
        "tags": sorted({str(t).strip() for t in tags if str(t).strip()}),
        "direction": str(direction or "").upper(),
        "status": "hypothesis",
        "first_seen_at": now,
        "last_seen_at": now,
        "observations": [],
        "occurrences": 0,
        "confirmations": 0,
        "contradictions": 0,
        "wins": 0,
        "losses": 0,
        "breakeven": 0,
        "sum_profit_pct": 0.0,
        "gross_win_pct": 0.0,
        "gross_loss_pct": 0.0,
        "sum_move_pct": 0.0,
        "sum_delay_seconds": 0.0,
        "profit_factor": 0.0,
        "win_rate": 0.0,
        "avg_move_pct": 0.0,
        "avg_delay_seconds": 0.0,
        "confidence": 0.0,
        "consecutive_losses": 0,
        "status_history": [],
        "self_critique": [],
    }


def _evict_if_full(kb: Dict[str, Any], new_key: str) -> None:
    if new_key in kb or len(kb) < RESEARCH_PATTERN_STATS_MAX:
        return
    oldest_key = min(kb, key=lambda k: kb[k].get("last_seen_at") or "")
    kb.pop(oldest_key, None)


def _recompute_stats(entry: Dict[str, Any]) -> None:
    wins = entry["wins"]
    losses = entry["losses"]
    total_decided = wins + losses
    entry["win_rate"] = round(wins / total_decided * 100.0, 2) if total_decided else 0.0

    gross_win = entry["gross_win_pct"]
    gross_loss = entry["gross_loss_pct"]
    if gross_loss > 0:
        entry["profit_factor"] = round(gross_win / gross_loss, 3)
    else:
        entry["profit_factor"] = round(gross_win, 3) if gross_win > 0 else 0.0

    occurrences = entry["occurrences"]
    entry["avg_move_pct"] = round(entry["sum_move_pct"] / occurrences, 4) if occurrences else 0.0
    entry["avg_delay_seconds"] = round(entry["sum_delay_seconds"] / occurrences, 1) if occurrences else 0.0

    # Confidence (spec section 15): decay-weighted win rate over what's still in
    # the bounded observations window, blended down for low sample size so a
    # brand-new pattern with 2 wins never reads as "62% confident" the way a
    # 200-observation pattern at the same raw win rate would.
    observations = entry.get("observations") or []
    now = _now()
    weighted_win = 0.0
    weighted_total = 0.0
    for obs in observations:
        if obs.get("outcome") not in ("win", "loss"):
            continue
        ts = _parse_iso(obs.get("ts"))
        age_days = (now - ts).total_seconds() / 86400.0 if ts else 999.0
        w = _decay_weight(age_days)
        weighted_total += w
        if obs.get("outcome") == "win":
            weighted_win += w
    decayed_win_rate = (weighted_win / weighted_total * 100.0) if weighted_total > 0 else 0.0
    sample_confidence = min(1.0, total_decided / float(RESEARCH_FULL_CONFIDENCE_OCCURRENCES))
    entry["confidence"] = round(decayed_win_rate * sample_confidence, 2)


def _classify_status(entry: Dict[str, Any]) -> str:
    """Pure function of the pattern's current numbers - spec section 13/15: no
    manual override, no "it used to work" grandfathering. 2026-08-10 revision
    (user review): a graduated maturity ladder replaces the old flat occurrence
    gate, and a long losing streak force-disables immediately regardless of
    maturity/PF - see config.py's RESEARCH_MATURITY_LADDER/RESEARCH_FAST_KILL_STREAK
    comments for why."""
    if entry.get("consecutive_losses", 0) >= RESEARCH_FAST_KILL_STREAK:
        return "disabled"

    maturity = _maturity_label(entry["occurrences"])
    if maturity not in ELIGIBLE_STATUSES:
        return maturity  # "hypothesis"/"candidate" - too young to ever gate

    pf = entry["profit_factor"]
    win_rate = entry["win_rate"]
    if pf >= RESEARCH_MIN_PROFIT_FACTOR and win_rate >= RESEARCH_MIN_WIN_RATE_PCT:
        return maturity  # "trusted" or "core"
    if pf >= RESEARCH_WATCH_PROFIT_FACTOR:
        return "watch"
    return "disabled"


def _apply_status_transition(entry: Dict[str, Any]) -> None:
    new_status = _classify_status(entry)
    old_status = entry.get("status", "hypothesis")
    if new_status == old_status:
        return
    entry["status_history"].append({
        "ts": _now_iso(),
        "from": old_status,
        "to": new_status,
        "profit_factor": entry["profit_factor"],
        "win_rate": entry["win_rate"],
        "occurrences": entry["occurrences"],
    })
    del entry["status_history"][:-STATUS_HISTORY_MAX]

    # Self-critique (spec section 8/"Самокритика"): a trusted/core pattern getting
    # demoted is exactly the "my hypothesis turned out wrong" moment the ТЗ asks
    # to log explicitly, not just silently recompute a number.
    if old_status in ELIGIBLE_STATUSES and new_status in ("watch", "disabled"):
        entry["self_critique"].append({
            "ts": _now_iso(),
            "pattern_key": entry["pattern_key"],
            "note": (
                f"Гіпотеза '{entry['pattern_key']}' перестала підтверджуватись: "
                f"PF {entry['profit_factor']:.2f}, winrate {entry['win_rate']:.1f}%. "
                f"Підтверджень: {entry['confirmations']}, спростувань: {entry['contradictions']}."
            ),
            "confidence_before": entry["confidence"],
        })
        del entry["self_critique"][:-SELF_CRITIQUE_MAX]

    entry["status"] = new_status


def _record_single(kb: Dict[str, Any], tags: List[str], direction: str, outcome: str,
                    profit_pct: float, move_pct: float, delay_seconds: float, ts: Optional[str]) -> Dict[str, Any]:
    """Core mutation, factored out of record_observation so record_observations_batch
    can apply many observations against one already-loaded `kb` dict instead of a
    separate load+save round-trip per observation (2026-08-11 hot-fix: with the
    WAIT/missed-opportunity feed, a single scan cycle can produce hundreds of
    observations - doing 800 individual load+save cycles of a JSON file was slow
    enough, especially under OneDrive sync, to stall the whole bot loop and make
    it look hung/unresponsive to Telegram)."""
    outcome = str(outcome or "pending").lower()
    pattern_key = build_pattern_key(tags, direction)

    if pattern_key not in kb:
        _evict_if_full(kb, pattern_key)
        kb[pattern_key] = _default_pattern(pattern_key, tags, direction)
    entry = kb[pattern_key]

    entry["last_seen_at"] = ts or _now_iso()
    entry["observations"].append({
        "ts": entry["last_seen_at"],
        "outcome": outcome,
        "profit_pct": _safe_float(profit_pct),
        "move_pct": _safe_float(move_pct),
        "delay_seconds": _safe_float(delay_seconds),
    })
    del entry["observations"][:-OBSERVATIONS_MAX]

    if outcome != "pending":
        entry["occurrences"] += 1
        entry["sum_move_pct"] += _safe_float(move_pct)
        entry["sum_delay_seconds"] += _safe_float(delay_seconds)
        p = _safe_float(profit_pct)
        entry["sum_profit_pct"] += p
        if outcome == "win":
            entry["wins"] += 1
            entry["confirmations"] += 1
            entry["gross_win_pct"] += max(p, 0.0)
            entry["consecutive_losses"] = 0
        elif outcome == "loss":
            entry["losses"] += 1
            entry["contradictions"] += 1
            entry["gross_loss_pct"] += abs(min(p, 0.0))
            entry["consecutive_losses"] = entry.get("consecutive_losses", 0) + 1
        else:
            entry["breakeven"] += 1

        _recompute_stats(entry)
        _apply_status_transition(entry)

    return entry


def record_observation(
    tags: List[str],
    direction: str,
    outcome: str,
    profit_pct: float = 0.0,
    move_pct: float = 0.0,
    delay_seconds: float = 0.0,
    ts: Optional[str] = None,
) -> Dict[str, Any]:
    """Append one observation of (tags, direction) and its outcome - 'win'/'loss'/
    'breakeven'/'pending'. For a single, standalone observation - see
    record_observations_batch for recording many at once without a load+save
    round-trip per item."""
    kb = _load_kb()
    entry = _record_single(kb, tags, direction, outcome, profit_pct, move_pct, delay_seconds, ts)
    _save_kb(kb)
    return entry


def record_observations_batch(observations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Same as calling record_observation() once per item in `observations`
    (each a dict of its kwargs), but with exactly one knowledge-base load and
    one save for the whole batch - see _record_single's docstring for why this
    exists. Returns the list of updated entries, same order as the input."""
    if not observations:
        return []
    kb = _load_kb()
    entries = [
        _record_single(
            kb,
            obs["tags"],
            obs["direction"],
            obs["outcome"],
            obs.get("profit_pct", 0.0),
            obs.get("move_pct", 0.0),
            obs.get("delay_seconds", 0.0),
            obs.get("ts"),
        )
        for obs in observations
    ]
    _save_kb(kb)
    return entries
    return entry


def get_pattern(pattern_key: str) -> Optional[Dict[str, Any]]:
    return _load_kb().get(pattern_key)


def similarity(tags_a: List[str], tags_b: List[str]) -> float:
    """Jaccard similarity (%) between two tag sets - spec section 6's 'Similarity
    Engine'. Deliberately a plain set-overlap ratio, not a trained embedding/ML
    model - honest about what it actually is, per the earlier pattern_report.py
    precedent of not overselling a simple heuristic."""
    a, b = set(tags_a), set(tags_b)
    if not a and not b:
        return 100.0
    union = a | b
    if not union:
        return 0.0
    return round(len(a & b) / len(union) * 100.0, 2)


def find_matches(
    tags: List[str],
    direction: Optional[str] = None,
    min_similarity: float = 0.0,
) -> List[Dict[str, Any]]:
    """Spec section 6 - rank every known pattern by similarity to the candidate
    tag set, optionally restricted to one direction."""
    kb = _load_kb()
    direction_norm = str(direction).upper() if direction else None
    matches = []
    for entry in kb.values():
        if direction_norm and entry.get("direction") != direction_norm:
            continue
        sim = similarity(tags, entry.get("tags") or [])
        if sim < min_similarity:
            continue
        matches.append({
            "pattern_key": entry["pattern_key"],
            "similarity_pct": sim,
            "occurrences": entry["occurrences"],
            "win_rate": entry["win_rate"],
            "profit_factor": entry["profit_factor"],
            "confidence": entry["confidence"],
            "status": entry["status"],
            "avg_move_pct": entry["avg_move_pct"],
            "avg_delay_seconds": entry["avg_delay_seconds"],
            "expected_value": round(entry["profit_factor"] * entry["avg_move_pct"], 4),
            "tags": entry["tags"],
        })
    matches.sort(key=lambda m: (m["similarity_pct"], m["occurrences"]), reverse=True)
    return matches


def evaluate_candidate(tags: List[str], direction: str) -> Dict[str, Any]:
    """Probability Engine (spec section 7) + Decision Explanation (spec section
    14) combined: finds the best-matching known pattern and decides whether it
    clears every gate. Returns allow=False for anything short of a fully proven
    pattern - there is no code path that opens a trade on a hypothesis.

    2026-08-10 revision (user review point #4): among every match that clears
    the similarity floor AND is already maturity-eligible (trusted/core), picks
    the one with the highest expected value (profit_factor * avg_move_pct), not
    just the single most textually-similar match - a 85%-similar pattern with a
    much bigger proven edge should win over a 94%-similar one with a thin edge.
    Falls back to the top-similarity match (for the "why not" explanation only)
    when nothing clears maturity yet."""
    matches = find_matches(tags, direction=direction, min_similarity=RESEARCH_MIN_SIMILARITY_PCT)

    if not matches:
        return {
            "allow": False,
            "best_match": None,
            "reason": f"Немає жодного відомого патерну зі схожістю >= {RESEARCH_MIN_SIMILARITY_PCT}%.",
            "explanation": {
                "why_now": "Ситуація не схожа на жоден накопичений патерн.",
                "matched_pattern": None,
                "similarity_pct": 0.0,
                "occurrences": 0,
                "profit_factor": 0.0,
                "win_rate": 0.0,
                "status": "unknown",
                "risk_factors": ["no_historical_match"],
            },
        }

    eligible = [m for m in matches if m["status"] in ELIGIBLE_STATUSES]
    best = max(eligible, key=lambda m: m["expected_value"]) if eligible else matches[0]

    gate_reasons = []
    if best["status"] not in ELIGIBLE_STATUSES:
        gate_reasons.append(f"статус патерну '{best['status']}', не {ELIGIBLE_STATUSES}")
    if best["profit_factor"] < RESEARCH_MIN_PROFIT_FACTOR:
        gate_reasons.append(f"PF {best['profit_factor']:.2f} < {RESEARCH_MIN_PROFIT_FACTOR}")
    if best["win_rate"] < RESEARCH_MIN_WIN_RATE_PCT:
        gate_reasons.append(f"winrate {best['win_rate']:.1f}% < {RESEARCH_MIN_WIN_RATE_PCT}%")

    allow = not gate_reasons
    candidate_tags = {str(t).strip() for t in tags}
    pattern_tags = set(best["tags"])
    risk_factors = sorted(candidate_tags - pattern_tags)  # present now, not part of the proven signature

    if allow:
        reason = (
            f"Патерн '{best['pattern_key']}' зустрічався {best['occurrences']} разів, "
            f"winrate {best['win_rate']:.1f}%, PF {best['profit_factor']:.2f}, "
            f"EV {best['expected_value']:.2f}, схожість {best['similarity_pct']:.1f}%."
        )
    else:
        reason = "Найкращий збіг не проходить гейт: " + "; ".join(gate_reasons)

    return {
        "allow": allow,
        "best_match": best,
        "reason": reason,
        "explanation": {
            "why_now": reason,
            "matched_pattern": best["pattern_key"],
            "similarity_pct": best["similarity_pct"],
            "occurrences": best["occurrences"],
            "profit_factor": best["profit_factor"],
            "win_rate": best["win_rate"],
            "expected_value": best["expected_value"],
            "status": best["status"],
            "risk_factors": risk_factors or ["none_identified"],
        },
    }


def list_patterns(status: Optional[str] = None) -> List[Dict[str, Any]]:
    """Pattern Ranking (spec section 12) - full listing, most-observed first."""
    kb = _load_kb()
    entries = list(kb.values())
    if status:
        entries = [e for e in entries if e.get("status") == status]
    entries.sort(key=lambda e: (e["occurrences"], e["profit_factor"]), reverse=True)
    return entries
