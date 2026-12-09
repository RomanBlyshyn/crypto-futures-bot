"""On-demand demo-trading performance report (2026-08-08, ТЗ item 9).

Prints the metrics needed to judge whether the model-optimization changes (min
expected-profit-after-fees gate, Max Holding Time, per-leg RR/runner stats) are
actually working, and to compare Trend Following against Momentum. Recomputes
fresh from demo_trade_log.json (same "always reflect current code, not a stale
cached file" principle as score_audit.py) rather than trusting the persisted
demo_trade_stats.json snapshot. Run directly: `python trade_report.py`.
"""

import demo_trade_manager as dtm

MIN_TRADES_FOR_RELIABLE_REPORT = 100


def _print_core_metrics(stats: dict, indent: str = "") -> None:
    print(f"{indent}Closed trades:            {stats.get('closed_trades')}")
    print(f"{indent}Trade win rate:           {stats.get('trade_win_rate')}%")
    print(f"{indent}Profit factor:            {stats.get('profit_factor')}")
    print(f"{indent}Expectancy (USDT):        {stats.get('expectancy_usdt')}")
    print(f"{indent}Average RR (blended):     {stats.get('average_rr')}")
    print(f"{indent}  - TP1 leg:              {stats.get('average_rr_tp1_leg')}")
    print(f"{indent}  - Runner leg:           {stats.get('average_rr_runner_leg')}")
    print(f"{indent}  - Full stop (no TP1):   {stats.get('average_rr_full_stop')}")
    # pct_reached_tp1/total_fees_usdt/total_funding_usdt/max_drawdown_pct only
    # exist on the top-level summary, not the per-strategy breakdown.
    if "pct_reached_tp1" in stats:
        print(f"{indent}TP1 reach rate:           {stats.get('pct_reached_tp1')}%")
    else:
        reached = stats.get("trades_reached_tp1") or 0
        closed = stats.get("closed_trades") or 0
        rate = round(reached / closed * 100.0, 2) if closed else 0.0
        print(f"{indent}TP1 reach rate:           {rate}%")
    print(f"{indent}Runner efficiency:")
    print(f"{indent}  - Avg TP1 leg profit:   ${stats.get('avg_tp1_leg_profit_usdt')}")
    print(f"{indent}  - Avg runner leg profit:${stats.get('avg_runner_leg_profit_usdt')}")
    print(f"{indent}  - Median runner profit: ${stats.get('runner_median_profit_usdt')}")
    print(f"{indent}  - Total runner profit:  ${stats.get('runner_total_profit_usdt')}")
    # "Positive-close rate", not a win rate: SL moves to breakeven the instant TP1
    # fills and the trailing stop only ratchets favorably, so the runner's downside
    # is capped near zero while upside isn't - a high rate here mostly reflects
    # that mechanism working, not that the runner predicts trend continuation well
    # (see demo_trade_manager._runner_metrics' 2026-08-21 docstring for the real
    # numbers that confirmed this: 2 losses of a few cents vs 42 wins of $0.22-$8.69).
    print(f"{indent}  - Runner positive-close rate: {stats.get('runner_positive_close_rate')}%")
    print(f"{indent}  - Runner giveback %:    {stats.get('runner_giveback_pct_of_tp1')}%")
    print(f"{indent}  - Trailing-stop exits:  {stats.get('runner_trailing_exit_rate_pct')}%")
    print(f"{indent}  - Momentum exits:       {stats.get('runner_momentum_exit_rate_pct')}%")
    print(f"{indent}  - Avg runner duration:  {stats.get('average_runner_duration_seconds')}s")
    if "total_fees_usdt" in stats:
        print(f"{indent}Fees (USDT):              {stats.get('total_fees_usdt')}")
        print(f"{indent}Funding (USDT):           {stats.get('total_funding_usdt')}")
    if "max_drawdown_pct" in stats:
        print(f"{indent}Max drawdown:             ${stats.get('max_drawdown_usdt')} ({stats.get('max_drawdown_pct')}%)")
    else:
        print(f"{indent}Max drawdown:             ${stats.get('max_drawdown_usdt')}")
    print(f"{indent}Exit reason breakdown:")
    breakdown = stats.get("exit_reason_breakdown") or {}
    if not breakdown:
        print(f"{indent}  (none yet)")
    for reason, count in sorted(breakdown.items(), key=lambda kv: -kv[1]):
        print(f"{indent}  - {reason:28s} {count}")


def run() -> dict:
    stats = dtm.summarize_trade_log()
    closed_trades = int(stats.get("closed_trades") or 0)

    print("=" * 60)
    print("DEMO TRADING PERFORMANCE REPORT")
    print("=" * 60)
    if closed_trades < MIN_TRADES_FOR_RELIABLE_REPORT:
        print(
            f"\n[!] Insufficient data: {closed_trades}/{MIN_TRADES_FOR_RELIABLE_REPORT} "
            "closed trades - conclusions below are not yet reliable.\n"
        )

    print("\n--- Overall ---")
    _print_core_metrics(stats)

    by_strategy = stats.get("by_strategy") or {}
    for strategy_id, strategy_stats in sorted(by_strategy.items()):
        print(f"\n--- Strategy: {strategy_id} ---")
        _print_core_metrics(strategy_stats, indent="  ")

    print("\n" + "=" * 60)
    return stats


if __name__ == "__main__":
    run()
