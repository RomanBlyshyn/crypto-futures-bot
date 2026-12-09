"""BTC/ETH correlation analysis (2026-08-19 ТЗ).

Pure functions for measuring how closely a symbol's hourly price moves track
BTC-USDT/ETH-USDT's - the user's diagnosis of a 10/10 SHORT×TREND_DOWN sl_hit
cluster (2026-08-19, all within a 36-minute window) traced it to a broad BTC/
ETH-led rally the bot's per-symbol-only indicators had no way to see coming.
Step 1 of that follow-up: a real, historical correlation/beta measurement per
symbol, so any future reactive logic (extend a favorable TP, cut an adverse
position early on a BTC/ETH spike) only fires for symbols actually shown to
follow BTC/ETH, not applied blindly to everything.

Unwired - same staged-rollout discipline as every other engine this session
(structure_engine.py, setup_engine.py, risk_sizing.py): pure functions here,
a standalone analysis script writes the log, nothing touches a live trade
decision yet.
"""

from typing import Dict, List, Optional, Tuple


def compute_returns(closes: List[float]) -> List[float]:
    """Simple period-over-period % returns. Needs at least 2 closes;
    non-positive/missing closes break the chain (returns stop there rather
    than raising - callers should just get a shorter series)."""
    returns: List[float] = []
    for prev, cur in zip(closes, closes[1:]):
        if prev is None or cur is None or prev <= 0:
            continue
        returns.append((cur - prev) / prev)
    return returns


def _align(returns_a: List[float], returns_b: List[float]) -> Tuple[List[float], List[float]]:
    """Both return series must be walked in lockstep from the same aligned
    kline set by the caller - this just trims to the shorter length as a
    defensive floor, not a real alignment (real alignment happens by
    timestamp before compute_returns is ever called)."""
    n = min(len(returns_a), len(returns_b))
    return returns_a[-n:], returns_b[-n:]


def pearson_correlation(returns_a: List[float], returns_b: List[float]) -> Optional[float]:
    a, b = _align(returns_a, returns_b)
    n = len(a)
    if n < 10:
        return None

    mean_a = sum(a) / n
    mean_b = sum(b) / n
    cov = sum((a[i] - mean_a) * (b[i] - mean_b) for i in range(n))
    var_a = sum((x - mean_a) ** 2 for x in a)
    var_b = sum((x - mean_b) ** 2 for x in b)
    denom = (var_a * var_b) ** 0.5
    if denom == 0:
        return None
    return cov / denom


def compute_beta(returns_symbol: List[float], returns_reference: List[float]) -> Optional[float]:
    """OLS slope of symbol returns on reference (BTC/ETH) returns - "for a 1%
    BTC move, this symbol tends to move beta%%." Undefined (None) when the
    reference has zero variance (flat market) or too little data."""
    sym, ref = _align(returns_symbol, returns_reference)
    n = len(sym)
    if n < 10:
        return None

    mean_ref = sum(ref) / n
    mean_sym = sum(sym) / n
    cov = sum((ref[i] - mean_ref) * (sym[i] - mean_sym) for i in range(n))
    var_ref = sum((x - mean_ref) ** 2 for x in ref)
    if var_ref == 0:
        return None
    return cov / var_ref


CORRELATION_HIGH = "HIGH"
CORRELATION_MODERATE = "MODERATE"
CORRELATION_LOW = "LOW"
CORRELATION_NEGATIVE = "NEGATIVE"
CORRELATION_UNKNOWN = "UNKNOWN"


def classify_correlation(corr: Optional[float]) -> str:
    if corr is None:
        return CORRELATION_UNKNOWN
    if corr <= -0.2:
        return CORRELATION_NEGATIVE
    if corr >= 0.6:
        return CORRELATION_HIGH
    if corr >= 0.3:
        return CORRELATION_MODERATE
    return CORRELATION_LOW


def analyze_symbol_correlation(
    symbol: str,
    symbol_closes: List[float],
    btc_closes: List[float],
    eth_closes: List[float],
) -> Dict[str, object]:
    """Correlation/beta of one symbol's hourly returns against both BTC and
    ETH over whatever history all three series share. Closes must already be
    aligned to the same timestamps by the caller (see the standalone analysis
    script's fetch step) - this only trims to the shortest length as a floor,
    it does not itself match candles by time."""
    sym_returns = compute_returns(symbol_closes)
    btc_returns = compute_returns(btc_closes)
    eth_returns = compute_returns(eth_closes)

    corr_btc = pearson_correlation(sym_returns, btc_returns)
    corr_eth = pearson_correlation(sym_returns, eth_returns)
    beta_btc = compute_beta(sym_returns, btc_returns)
    beta_eth = compute_beta(sym_returns, eth_returns)

    n_a, n_b = _align(sym_returns, btc_returns)
    return {
        "symbol": symbol,
        "corr_btc": round(corr_btc, 4) if corr_btc is not None else None,
        "corr_eth": round(corr_eth, 4) if corr_eth is not None else None,
        "beta_btc": round(beta_btc, 4) if beta_btc is not None else None,
        "beta_eth": round(beta_eth, 4) if beta_eth is not None else None,
        "classification_btc": classify_correlation(corr_btc),
        "classification_eth": classify_correlation(corr_eth),
        "n_periods": len(n_a),
    }
