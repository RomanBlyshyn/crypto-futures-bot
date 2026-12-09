"""On-demand cross-symbol pattern-analytics report (2026-08-08, "Positive
Pattern Learning" ТЗ, scoped-down slice).

Pools every symbol's entry_outcomes (coin_memory.py, populated by the
entry-quality-overhaul Phase 1 work plus this slice's widened entry_snapshot)
into one flat list and prints win-rate breakdowns and a simple factor-lift
table. Read-only: nothing here writes back into coin_memory.py, config.py, or
any file the bot reads - it never influences a trading decision. Recomputes
fresh from memory/*.json every run, same "reflect current data, never trust a
stale cache" principle as trade_report.py/score_audit.py.

The factor-lift table is an honest approximation (win-rate-in-bucket minus
overall win-rate), not a trained model or real feature-importance score - do
not oversell it as more than that when reading the output.

Run directly: `python pattern_report.py`
Add `--ai` to also print a provider-generated narrative summary of the
winning-trade buckets (uses the same OpenRouter/Anthropic/OpenAI plumbing as
ai.py's other calls) - purely informational, never applied back to the bot.
"""

import sys
from typing import Any, Dict, List, Optional, Tuple

import coin_memory

MIN_BUCKET_SIZE = 8
MIN_TOTAL_FOR_RELIABLE_REPORT = 50

NUMERIC_FIELDS = ("rsi", "volume_ratio", "atr_percent", "distance_to_ema20_pct", "range_position_pct")
CATEGORICAL_FIELDS = ("strategy_id", "market_regime", "ema_trend")


def _load_all_entry_outcomes() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for symbol in coin_memory._list_symbol_files():
        profile = coin_memory.load_symbol_profile(symbol)
        for row in profile.get("entry_outcomes") or []:
            if isinstance(row, dict):
                enriched = dict(row)
                enriched["symbol"] = symbol
                rows.append(enriched)
    return rows


def _win_rate(rows: List[Dict[str, Any]]) -> Optional[float]:
    if not rows:
        return None
    wins = sum(1 for r in rows if r.get("outcome") == "win")
    return round(wins / len(rows) * 100.0, 2)


def _group_by_categorical_combo(rows: List[Dict[str, Any]], fields: Tuple[str, ...]) -> Dict[tuple, List[Dict[str, Any]]]:
    groups: Dict[tuple, List[Dict[str, Any]]] = {}
    for r in rows:
        key = tuple(r.get(f) for f in fields)
        if any(v is None for v in key):
            continue
        groups.setdefault(key, []).append(r)
    return groups


def _numeric_tercile_buckets(rows: List[Dict[str, Any]], field: str) -> Dict[str, List[Dict[str, Any]]]:
    values = sorted(
        ((r.get(field), r) for r in rows if isinstance(r.get(field), (int, float))),
        key=lambda pair: pair[0],
    )
    n = len(values)
    if n < MIN_BUCKET_SIZE * 3:
        return {}

    third = n // 3
    low = [r for _, r in values[:third]]
    mid = [r for _, r in values[third: 2 * third]]
    high = [r for _, r in values[2 * third:]]
    lo_bound = values[third - 1][0]
    hi_bound = values[2 * third][0]
    return {
        f"{field} <= {lo_bound:.4g}": low,
        f"{lo_bound:.4g} < {field} <= {hi_bound:.4g}": mid,
        f"{field} > {hi_bound:.4g}": high,
    }


def _print_categorical_breakdown(rows: List[Dict[str, Any]], overall_rate: float) -> None:
    print("\n--- Win rate by strategy / regime / EMA trend ---")
    print(f"(minimum {MIN_BUCKET_SIZE} trades per group; overall baseline: {overall_rate}%)")
    groups = _group_by_categorical_combo(rows, CATEGORICAL_FIELDS)
    printed = 0
    for key, group_rows in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if len(group_rows) < MIN_BUCKET_SIZE:
            continue
        rate = _win_rate(group_rows)
        label = " + ".join(str(v) for v in key)
        print(f"  {label}: {len(group_rows)} trades, {rate}% win rate")
        printed += 1
    if printed == 0:
        print("  (no group yet has >= minimum sample size)")


def _factor_lift_table(rows: List[Dict[str, Any]], overall_rate: float) -> List[Tuple[str, int, float, float]]:
    print("\n--- Factor lift vs. baseline (approximation, not a trained model) ---")
    print(f"(minimum {MIN_BUCKET_SIZE} trades per bucket; overall baseline: {overall_rate}%)")
    lifts: List[Tuple[str, int, float, float]] = []

    for field in NUMERIC_FIELDS:
        for label, bucket_rows in _numeric_tercile_buckets(rows, field).items():
            if len(bucket_rows) < MIN_BUCKET_SIZE:
                continue
            rate = _win_rate(bucket_rows)
            if rate is None:
                continue
            lifts.append((label, len(bucket_rows), rate, round(rate - overall_rate, 2)))

    for field in CATEGORICAL_FIELDS:
        for key, group_rows in _group_by_categorical_combo(rows, (field,)).items():
            if len(group_rows) < MIN_BUCKET_SIZE:
                continue
            rate = _win_rate(group_rows)
            if rate is None:
                continue
            lifts.append((f"{field}={key[0]}", len(group_rows), rate, round(rate - overall_rate, 2)))

    lifts.sort(key=lambda t: -abs(t[3]))
    if not lifts:
        print("  (no factor yet has >= minimum sample size)")
    for label, count, rate, lift in lifts:
        sign = "+" if lift >= 0 else ""
        print(f"  {label:40s} n={count:<4d} win_rate={rate:>6.2f}%  lift={sign}{lift:.2f}pp")

    return lifts


def _print_ai_summary(rows: List[Dict[str, Any]], lifts: List[Tuple[str, int, float, float]], overall_rate: float) -> None:
    import ai

    print("\n--- AI summary (read-only, not applied to the bot) ---")
    payload = {
        "task": (
            "These are aggregate statistics about trades (wins and losses) from a "
            "crypto futures trading bot's own history. Summarize what the winning "
            "trades have in common in plain language, based only on the "
            "factor_lift_table given. Do not invent rules or factors not supported "
            "by the data. If the sample size looks too small to draw a real "
            "conclusion, say so explicitly instead of guessing."
        ),
        "output_schema": {
            "summary": "string",
            "notable_factors": ["string"],
            "caveats": "string",
        },
        "overall_win_rate_pct": overall_rate,
        "total_trades": len(rows),
        "factor_lift_table": [
            {"factor": label, "sample_size": count, "win_rate_pct": rate, "lift_pp": lift}
            for label, count, rate, lift in lifts
        ],
    }

    try:
        parsed = ai._provider_json_response(payload, temperature=0.2, timeout=20)
        print(parsed.get("summary") or "(no summary returned)")
        for factor in parsed.get("notable_factors") or []:
            print(f"  - {factor}")
        if parsed.get("caveats"):
            print(f"Caveats: {parsed.get('caveats')}")
    except Exception as exc:
        print(f"[!] AI summary unavailable: {exc}")


def run(use_ai: bool = False) -> Dict[str, Any]:
    rows = _load_all_entry_outcomes()
    total = len(rows)
    overall_rate = _win_rate(rows) or 0.0

    print("=" * 60)
    print("POSITIVE PATTERN LEARNING - CROSS-SYMBOL REPORT")
    print("=" * 60)
    if total < MIN_TOTAL_FOR_RELIABLE_REPORT:
        print(
            f"\n[!] Insufficient data: {total}/{MIN_TOTAL_FOR_RELIABLE_REPORT} "
            "pooled trade outcomes - conclusions below are not yet reliable.\n"
        )

    print(f"\nTotal trade outcomes pooled: {total}")
    print(f"Overall win rate:            {overall_rate}%")

    _print_categorical_breakdown(rows, overall_rate)
    lifts = _factor_lift_table(rows, overall_rate)

    if use_ai:
        _print_ai_summary(rows, lifts, overall_rate)

    print("\n" + "=" * 60)
    return {"total": total, "overall_win_rate": overall_rate, "lifts": lifts}


if __name__ == "__main__":
    run(use_ai="--ai" in sys.argv)
