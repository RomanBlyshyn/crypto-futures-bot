"""Persisted state for autonomous real trading (2026-08-21).

2026-08-23: the drawdown-pause mechanism (auto-halt new real opens + a
Telegram "Продовжити" button at a 10% loss from the starting deposit) was
removed here per explicit user request - they judged the fixed-starting-
deposit 10% threshold not correct for how the account should behave and asked
for the mechanism to be removed completely, not adjusted. The unrelated AI-
provider-unavailability half of the old two-reason pause (main.py's
_real_trading_paused) is untouched.

starting_deposit is still captured lazily here (the first live real balance
ever seen) - unrelated to the removed pause, it's the reference point
`/stats real`'s ROI% display anchors against.

2026-08-27: `is_paused`/`set_paused` add back a pause flag, but this is a
DIFFERENT mechanism from the one removed above, not a resurrection of it -
this one has NO automatic trigger at all (no threshold, no formula). It only
ever changes via the user's own explicit Telegram button tap ("Зупинити нові
позиції (реал)" / "Відновити нові позиції (реал)"), replacing the automatic
MAX_CONSECUTIVE_BOT_LOSSES circuit breaker the user asked to remove the same
day, judging a fixed streak count just as arbitrary as the old drawdown
threshold. Existing positions are never touched either way - only new real
opens check this flag (main._maybe_dispatch_real).
"""

import json
import os
from typing import Any, Dict

STATE_FILE = "real_trading_state.json"

_DEFAULT_STATE: Dict[str, Any] = {
    "starting_deposit": None,
    "new_opens_paused": False,
}


def load_state() -> Dict[str, Any]:
    if not os.path.exists(STATE_FILE):
        return dict(_DEFAULT_STATE)
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return dict(_DEFAULT_STATE)
        merged = dict(_DEFAULT_STATE)
        merged.update(data)
        return merged
    except (json.JSONDecodeError, OSError):
        return dict(_DEFAULT_STATE)


def save_state(state: Dict[str, Any]) -> None:
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


def capture_starting_deposit(current_balance: float) -> None:
    """Records the first live real balance ever seen as /stats real's ROI
    reference point - a no-op once it's already set, and ignores an invalid
    (missing/zero/negative) balance rather than locking in a bad reference."""
    if current_balance is None or current_balance <= 0:
        return
    state = load_state()
    if state.get("starting_deposit") is None:
        state["starting_deposit"] = current_balance
        save_state(state)


def is_paused() -> bool:
    return bool(load_state().get("new_opens_paused"))


def set_paused(paused: bool) -> None:
    state = load_state()
    state["new_opens_paused"] = bool(paused)
    save_state(state)
