"""Arbitrates between every registered strategy's proposal for a symbol and
returns the single winning trade decision (or None if nothing has enough edge to
trade) - ТЗ section 11. Adding a new strategy later means adding one import + one
line to STRATEGIES below.

Owns the post-proposal adjustments that used to live inline in
scanner.scan_symbol (trust-score confidence nudge, AI strategic-review
indicator-weight adjustments) - these apply to whichever strategy wins, not to
any one strategy specifically, so they belong here rather than duplicated in
every strategies/*.py module.

2026-08-07: manipulation_risk and trust_score no longer touch the *exported*
`confidence` (main._compute_final_score already has its own dedicated
components for both - applying them here too double-counted each factor), and
the old hard `manipulation_risk >= 70 -> return None` veto was removed - no
module gets to bypass FinalScore outright anymore (consult_final_score's
critical_veto is the intended backstop for a genuinely dangerous case). Both
factors are still folded into a separate `sizing_confidence` used only for
TP/SL/entry-zone risk sizing, so that math is unchanged.
"""

from typing import Any, Dict, List, Optional

from ai_recommendations import get_ai_recommendations
from config import AI_INDICATOR_WEIGHT_ADJ_MAX, AI_RISKY_SYMBOL_PENALTY
from strategies import trend_following
from strategies.types import StrategyResult

STRATEGIES = [trend_following]


def _clamp(value, low, high):
    return max(low, min(value, high))


def _extract_reason_indicators(reason: Any) -> List[str]:
    if not isinstance(reason, str) or not reason.strip():
        return []
    return [item.strip() for item in reason.split(",") if item.strip()]


def _finalize(proposal: StrategyResult, df, analysis: Dict[str, Any]) -> Dict[str, Any]:
    """Everything select() does to the arbitration winner: manipulation/trust
    sizing, AI indicator/risky-symbol strategic adjustment, the shared entry/SL/TP
    math."""
    winner = proposal
    signal = winner.signal
    reason = winner.reason

    # 2026-08-07: confidence and sizing_confidence deliberately diverge here.
    # manipulation_risk and trust_score already have their own dedicated
    # FinalScore components (main._manipulation_penalty/_trust_score_component) -
    # applying them here too, on top of the confidence that ALSO feeds FinalScore's
    # own "confidence" component, double-counted both factors. `confidence` (the
    # exported, decision-facing value) now stops at the AI strategy-weight-adjusted
    # winner value plus the AI-strategic adjustment below - it no longer duplicates
    # manipulation/trust. `sizing_confidence` keeps the full original chain so TP/SL/
    # entry-zone risk sizing (trend_following.calculate_trade_levels) is unchanged -
    # this pass is scoped to fixing scoring duplication, not risk sizing.
    confidence = winner.confidence
    sizing_confidence = winner.confidence

    manipulation_risk = int(analysis.get("manipulation_risk") or 0)
    # No longer subtracted from confidence and no longer vetoes the trade outright
    # (removed hard `manipulation_risk >= 70 -> return None` cutoff) - manipulation
    # risk already fully reaches the decision via its own FinalScore penalty
    # component; a critical case is still caught by consult_final_score's
    # critical_veto downstream. Still folded into sizing_confidence only.
    sizing_confidence = int(_clamp(sizing_confidence - manipulation_risk * 0.35, 0, 100))

    trust_score = analysis.get("trust_score")
    trust_score = 50 if trust_score is None else int(trust_score)
    trust_adjustment = 0
    if trust_score >= 80:
        trust_adjustment = 5
    elif trust_score < 40:
        trust_adjustment = -10
    elif trust_score < 50:
        trust_adjustment = -5
    # Informational only now (not applied to the exported confidence) - trust
    # already has its own dedicated FinalScore component. Still folded into
    # sizing_confidence only.
    sizing_confidence = int(_clamp(sizing_confidence + trust_adjustment, 0, 100))

    ai_recs = get_ai_recommendations()
    weight_adjustments = ai_recs.get("indicator_weight_adjustments")
    ai_weight_adjustment = 0.0
    if isinstance(weight_adjustments, dict):
        for token in _extract_reason_indicators(reason):
            try:
                adj = float(weight_adjustments.get(token, 0.0))
            except (TypeError, ValueError):
                adj = 0.0
            ai_weight_adjustment += _clamp(adj, -AI_INDICATOR_WEIGHT_ADJ_MAX, AI_INDICATOR_WEIGHT_ADJ_MAX)
    risky_symbols = ai_recs.get("risky_symbols")
    symbol = analysis.get("symbol")
    ai_risk_penalty = -AI_RISKY_SYMBOL_PENALTY if isinstance(risky_symbols, list) and symbol in risky_symbols else 0
    ai_strategic_adjustment = ai_weight_adjustment + ai_risk_penalty

    if ai_strategic_adjustment:
        # This IS applied to the exported confidence (unlike manipulation/trust
        # above) - it has no separate FinalScore component of its own today, so
        # applying it here isn't a duplicate. Surfaced as its own labeled field
        # below so it's no longer invisible to FinalScore's diagnostic logging.
        confidence = int(_clamp(confidence + ai_strategic_adjustment, 0, 100))
        sizing_confidence = int(_clamp(sizing_confidence + ai_strategic_adjustment, 0, 100))
        reason = f"{reason}, AI review adj {ai_strategic_adjustment:+.0f}"

    probability = trend_following.calculate_probability(confidence)

    entry = round(float(analysis["price"]), 6)
    entry_min, entry_max, sl, tp1, tp2, tp3, tp4, rr, eta = trend_following.calculate_trade_levels(
        signal, entry, analysis["atr_raw"], df, analysis["volume_ratio"], analysis["atr_percent"], sizing_confidence,
    )

    return {
        "signal": signal,
        "trend": winner.trend,
        "strength": winner.strength,
        "confidence": confidence,
        "probability": probability,
        "trust_adjustment": trust_adjustment,
        "ai_strategic_adjustment": ai_strategic_adjustment,
        "entry": entry,
        "entry_min": entry_min,
        "entry_max": entry_max,
        "sl": sl,
        "tp1": tp1,
        "tp2": tp2,
        "tp3": tp3,
        "tp4": tp4,
        "rr": rr,
        "eta": eta,
        "reason": reason,
        "strategy_id": winner.strategy_id,
        "market_regime": analysis.get("market_regime"),
    }


def select(df, analysis: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Returns the winning trade decision, or None if no strategy proposed
    anything this scan."""
    proposals: List[StrategyResult] = []
    for strategy_module in STRATEGIES:
        try:
            result = strategy_module.analyze(df, analysis)
        except Exception as exc:
            print(f"{strategy_module.STRATEGY_ID}: {exc}")
            result = None
        if result is not None:
            proposals.append(result)

    if not proposals:
        return None

    # AI strategic review can nudge a strategy's own confidence based on its
    # recent profit_factor/expectancy trend - applied before ranking so it's
    # reflected in the exported confidence, not just an invisible side effect.
    strategy_weight_adjustments = get_ai_recommendations().get("strategy_weight_adjustments")
    if isinstance(strategy_weight_adjustments, dict):
        for proposal in proposals:
            try:
                adj = float(strategy_weight_adjustments.get(proposal.strategy_id, 0.0))
            except (TypeError, ValueError):
                adj = 0.0
            adj = _clamp(adj, -AI_INDICATOR_WEIGHT_ADJ_MAX, AI_INDICATOR_WEIGHT_ADJ_MAX)
            proposal.confidence = int(_clamp(proposal.confidence + adj, 0, 100))

    # Highest confidence wins; tie-break by rr - same key scan() itself already
    # sorts the final result list by, so ranking stays consistent end to end.
    proposals.sort(key=lambda r: (r.confidence, r.rr), reverse=True)
    return _finalize(proposals[0], df, analysis)
