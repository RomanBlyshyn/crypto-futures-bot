"""Weekend trading window - 2026-08-23 user request. Real losses since Saturday
correlated cleanly with a weekend-specific performance drop confirmed in demo's
own parameter-identical history over the same week: Wed/Thu/Fri win rate
54.1%/61.4%/69.1% (+$49.75/+$131.22/+$248.60), Sat/Sun 28.3%/16.7%
(-$89.22/-$63.72) - same code, same thresholds, only the calendar day differs.
Rather than trying to out-guess weekend market behavior with a score/threshold
tweak, the bot simply stops opening NEW positions across the weekend and
resumes when US markets reopen - crypto trades 24/7 but liquidity/participation
still visibly tracks the traditional market week. Existing positions are
untouched - SL/TP/trailing/breakeven/runner-exit management keeps running
exactly as always regardless of this window; only new-open dispatch checks it.

Window: closed from Friday 16:00 ET (US stock market close) through Monday
09:30 ET (US stock market open). America/New_York handles the EST/EDT
daylight-saving transition automatically - never hardcode a UTC offset here.
"""

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo

_EASTERN = ZoneInfo("America/New_York")

_MONDAY = 0
_FRIDAY = 4
_SATURDAY = 5
_SUNDAY = 6

_CLOSE_HOUR, _CLOSE_MINUTE = 16, 0
_OPEN_HOUR, _OPEN_MINUTE = 9, 30

STATE_FILE = "trading_calendar_state.json"


def is_weekend_trading_closed(now: Optional[datetime] = None) -> bool:
    """True from Friday 16:00 ET through Monday 09:30 ET (inclusive/exclusive
    at the boundaries respectively - closed AT 16:00 Friday, open AT 09:30
    Monday). `now` defaults to the real current time; pass a specific datetime
    (naive treated as UTC, aware converted directly) for testing."""
    if now is None:
        now = datetime.now(timezone.utc)
    elif now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    local = now.astimezone(_EASTERN)
    weekday = local.weekday()
    minute_of_day = local.hour * 60 + local.minute

    if weekday == _FRIDAY:
        return minute_of_day >= _CLOSE_HOUR * 60 + _CLOSE_MINUTE
    if weekday in (_SATURDAY, _SUNDAY):
        return True
    if weekday == _MONDAY:
        return minute_of_day < _OPEN_HOUR * 60 + _OPEN_MINUTE
    return False


def _load_state() -> Dict[str, Any]:
    if not os.path.exists(STATE_FILE):
        return {"last_known_closed": None}
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {"last_known_closed": None}
    except (json.JSONDecodeError, OSError):
        return {"last_known_closed": None}


def _save_state(state: Dict[str, Any]) -> None:
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def check_transition(now: Optional[datetime] = None) -> Optional[str]:
    """Returns "closed"/"open" exactly once per real transition, None otherwise
    - persists the observed state so the caller (main.py) only sends a Telegram
    announcement on an actual edge, not every throttled tick. The very first
    call ever (no persisted state yet, e.g. a fresh restart) always returns
    None even if currently closed - avoids re-announcing an already-known
    window on every bot restart mid-weekend; the gate itself still applies
    regardless of whether this fires."""
    closed_now = is_weekend_trading_closed(now)
    state = _load_state()
    last = state.get("last_known_closed")
    state["last_known_closed"] = closed_now
    _save_state(state)

    if last is None:
        return None
    if closed_now and not last:
        return "closed"
    if not closed_now and last:
        return "open"
    return None
