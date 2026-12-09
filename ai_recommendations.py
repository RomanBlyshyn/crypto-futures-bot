"""TTL-cached reader of the low-frequency AI strategic review's last recommendations
(memory/_learning_state.json, written by learning_engine.py). Kept in its own tiny
module (moved out of scanner.py) so both strategies/*.py and trade_selector.py can
read it without a circular import - scanner.py imports trade_selector, which
imports strategies, so neither of those can import back from scanner.py.
"""

import json
import os
import time
from typing import Any, Dict

from config import AI_RECOMMENDATIONS_RELOAD_SECONDS

STATE_FILE = os.path.join("memory", "_learning_state.json")
_cache: Dict[str, Any] = {"loaded_at": 0.0, "data": {}}


def get_ai_recommendations() -> Dict[str, Any]:
    now = time.time()
    if now - _cache["loaded_at"] < AI_RECOMMENDATIONS_RELOAD_SECONDS:
        return _cache["data"]

    data: Dict[str, Any] = {}
    try:
        if os.path.exists(STATE_FILE):
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                state = json.load(f)
            if isinstance(state, dict):
                review = state.get("ai_review")
                if isinstance(review, dict) and isinstance(review.get("last_recommendations"), dict):
                    data = review["last_recommendations"]
    except Exception:
        pass

    _cache["loaded_at"] = now
    _cache["data"] = data
    return data
