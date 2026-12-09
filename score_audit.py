"""Standalone, read-only FinalScore calibration audit (2026-08-07).

Runs a real scan (scanner.scan() - no order placement, no state writes;
register_scan_batch is only called from main.main(), not scanner.scan()) and
prints the core FinalScore distribution (no AI term) plus a per-component
mean/min/max/stdev breakdown, so a future recalibration can be checked against
real data instead of guesswork. Run directly: `python score_audit.py`.
"""

import statistics

import coin_memory
import main as main_module
import scanner

NEUTRAL_PERF = {"bot_win_rate": 50.0, "bot_realized_profit_usdt": 0.0, "bot_realized_events": 0}


def run():
    results = scanner.scan()
    print(f"\nRaw signals produced: {len(results)}")

    rows = []
    for coin in results:
        # get_symbol_trust_score (used by scan_symbol) reads a cached trust_score field
        # that's only refreshed on disk by register_scan_batch/register_learning_batch/
        # trade-close writes during a real main.main() cycle - a read-only scanner.scan()
        # never triggers that refresh, so the cached field can lag behind the current
        # formula in coin_memory.py. Recompute fresh here so this audit always reflects
        # the code as it is right now, not whatever was last persisted to disk.
        symbol = coin.get("symbol")
        try:
            fresh_trust = coin_memory._compute_trust_score(coin_memory.load_symbol_profile(symbol))
            coin["trust_score"] = fresh_trust
        except Exception:
            pass
        core = main_module._compute_final_score(coin, NEUTRAL_PERF)
        rows.append((coin.get("symbol"), core["score"], core["components"], coin))
    rows.sort(key=lambda r: r[1], reverse=True)

    print("\n--- Score histogram (core FinalScore, no AI term) ---")
    buckets = {}
    for _, score, _, _ in rows:
        b = int(score // 10) * 10
        buckets[b] = buckets.get(b, 0) + 1
    for b in range(-30, 110, 10):
        if b in buckets:
            print(f"{b:>4} - {b + 9:<4}: {buckets[b]}")

    print("\n--- Per-component stats (mean/min/max/stdev) ---")
    all_keys = set()
    for _, _, comps, _ in rows:
        all_keys.update(comps.keys())
    for key in sorted(all_keys):
        values = [comps.get(key, 0.0) for _, _, comps, _ in rows]
        if values:
            print(
                f"{key:14s} mean={statistics.mean(values):6.2f} min={min(values):6.2f} "
                f"max={max(values):6.2f} stdev={(statistics.stdev(values) if len(values) > 1 else 0.0):6.2f}"
            )

    print("\n--- Top 10 coins by core FinalScore ---")
    for symbol, score, comps, coin in rows[:10]:
        print(
            f"{symbol:14s} score={score:6.2f} components={comps} rr={coin.get('rr')} "
            f"conf={coin.get('confidence')} regime={coin.get('market_regime')} "
            f"trust={coin.get('trust_score')} vol_ratio={coin.get('volume_ratio')}"
        )

    return rows


if __name__ == "__main__":
    run()
