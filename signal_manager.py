import json
import os
from datetime import datetime

from config import SIGNAL_RESEND_COOLDOWN_SECONDS, SIGNAL_RESEND_MIN_ENTRY_MOVE_PCT

STATE_FILE = "state.json"
DEFAULT_RESEND_COOLDOWN_SECONDS = SIGNAL_RESEND_COOLDOWN_SECONDS


def _now_iso():
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def _parse_iso(ts):
    if not ts or not isinstance(ts, str):
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except Exception:
        return None


def _resend_cooldown_seconds():
    raw = os.getenv("SIGNAL_RESEND_COOLDOWN_SECONDS", str(DEFAULT_RESEND_COOLDOWN_SECONDS))
    try:
        return max(0, int(raw))
    except Exception:
        return DEFAULT_RESEND_COOLDOWN_SECONDS


def load_state():

    if not os.path.exists(STATE_FILE):
        return {}

    try:

        with open(
            STATE_FILE,
            "r",
            encoding="utf-8"
        ) as f:

            return json.load(f)

    except Exception:

        return {}


def save_state(state):

    with open(
        STATE_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            state,
            f,
            indent=4,
            ensure_ascii=False
        )


def _is_fresh_opportunity(entry, rr, last_entry, last_rr):
    """A same-direction resend within the cooldown window is worth sending anyway if
    the entry price moved enough to be a genuinely different trade, not a re-trigger
    of the same setup - the recalculated RR moving along with it confirms a real
    market change rather than noise."""
    try:
        entry_val = float(entry)
        last_entry_val = float(last_entry)
    except (TypeError, ValueError):
        return False
    if last_entry_val <= 0:
        return False

    entry_move_pct = abs(entry_val - last_entry_val) / last_entry_val * 100.0
    if entry_move_pct < SIGNAL_RESEND_MIN_ENTRY_MOVE_PCT:
        return False

    try:
        rr_val = float(rr)
    except (TypeError, ValueError):
        return True  # no RR to compare against - the entry move alone is enough

    return rr_val > 0


def should_send(symbol, signal, entry=None, rr=None):

    state = load_state()
    cooldown = _resend_cooldown_seconds()

    symbol_state = state.get(symbol)
    if isinstance(symbol_state, dict):
        last_signal = symbol_state.get("last_signal")
        last_sent_at = symbol_state.get("last_sent_at")
        last_entry = symbol_state.get("last_entry")
        last_rr = symbol_state.get("last_rr")
    else:
        # Backward compatibility: old state format stored plain string per symbol.
        last_signal = symbol_state
        last_sent_at = None
        last_entry = None
        last_rr = None

    if last_signal == signal:
        if cooldown > 0:
            last_dt = _parse_iso(last_sent_at)
            if last_dt is not None:
                now_dt = datetime.now(last_dt.tzinfo)
                elapsed = (now_dt - last_dt).total_seconds()
                if elapsed < cooldown and not _is_fresh_opportunity(entry, rr, last_entry, last_rr):
                    return False

    state[symbol] = {
        "last_signal": signal,
        "last_sent_at": _now_iso(),
        "last_entry": entry,
        "last_rr": rr,
        "send_count": (int(symbol_state.get("send_count") or 0) + 1) if isinstance(symbol_state, dict) else 1,
    }

    save_state(state)

    return True


def reset_symbol(symbol):

    state = load_state()

    if symbol in state:

        del state[symbol]

        save_state(state)


def clear_state():

    save_state({})