import json
import time
import uuid

import requests

from config import CHAT_ID, TOKEN, TP_SPLIT_PCTS

PENDING_ACTIONS_FILE = "pending_actions.json"


def _read_json(path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _write_json(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4, ensure_ascii=False)


def load_pending_actions():
    return _read_json(PENDING_ACTIONS_FILE, {})


def save_pending_actions(actions):
    _write_json(PENDING_ACTIONS_FILE, actions)


def register_callback_payload(action, payload):
    actions = load_pending_actions()
    token = str(uuid.uuid4())
    actions[token] = {
        "action": action,
        "payload": payload,
        "created_at": int(time.time()),
    }
    save_pending_actions(actions)
    return token


def load_callback_payload(token):
    actions = load_pending_actions()
    return actions.get(token)


def remove_callback_payload(token):
    actions = load_pending_actions()
    if token in actions:
        del actions[token]
        save_pending_actions(actions)


def format_message(coin):
    symbol = coin.get("symbol")
    signal = coin.get("signal")
    confidence = coin.get("confidence")
    entry = coin.get("entry")
    sl = coin.get("sl")
    tp1 = coin.get("tp1")
    tp2 = coin.get("tp2")
    leverage = coin.get("leverage") or coin.get("risk_data", {}).get("recommended_leverage")
    rr = coin.get("rr")
    reason = coin.get("reason")
    ai_review = coin.get("ai_review") if isinstance(coin.get("ai_review"), dict) else None
    memory_insights = coin.get("memory_insights") if isinstance(coin.get("memory_insights"), dict) else None

    signal_upper = str(signal or "").upper()
    direction_emoji = "🟢" if signal_upper in ("LONG", "BUY") else "🔴"

    lines = [
        f"<b>{symbol}</b>",
        f"{direction_emoji} Сигнал: <b>{signal}</b>",
        f"📈 Довіра: <b>{confidence}</b>%",
        f"🎯 Вхід: <code>{entry}</code>",
        f"🛑 SL: <code>{sl}</code>",
        f"🎯 TP1 ({TP_SPLIT_PCTS[0]}%): <code>{tp1}</code>  🏃 Runner ({TP_SPLIT_PCTS[1]}%, трейлінг від {tp2}): <code>трейлінг-стоп</code>",
        f"⚙️ Леверидж: <b>{leverage}</b>",
        f"📊 RR: <b>{rr}</b>",
    ]

    why_lines = []

    if reason:
        why_lines.append(f"Техніка: {reason}")

    if memory_insights:
        if memory_insights.get("known"):
            summary = memory_insights.get("summary")
            if summary:
                why_lines.append(f"Пам'ять: {summary}")

            tags = memory_insights.get("behavior_tags") if isinstance(memory_insights.get("behavior_tags"), list) else []
            if tags:
                why_lines.append(f"Характер: {', '.join(tags[:4])}")

            best_pattern = memory_insights.get("best_pattern")
            best_wr = memory_insights.get("best_pattern_win_rate_pct")
            best_events = memory_insights.get("best_pattern_events")
            if best_pattern and best_wr is not None and best_events:
                why_lines.append(f"Кращий патерн: {best_pattern} ({best_wr:.1f}% за {int(best_events)} подій)")
        elif memory_insights.get("summary"):
            why_lines.append(f"Пам'ять: {memory_insights.get('summary')}")

    if ai_review:
        ai_source = ai_review.get("source") or "AI"
        ai_score = ai_review.get("score")
        ai_reason = ai_review.get("reason") or ""
        why_lines.append(f"AI ({ai_source}): score {ai_score} | {ai_reason}")

    if why_lines:
        lines.append("❓ <b>Чому:</b>")
        for item in why_lines:
            lines.append(f"• {item}")

    return "\n".join(lines)


def format_autonomous_open_message(trade):
    """2026-08-21: informational-only counterpart to format_message - sent
    AFTER an autonomous real open already happened (no buttons, nothing to
    confirm), built from the actually-placed trade record (trade_manager.
    get_active_trade), never a pre-execution estimate. See
    REAL_AUTONOMOUS_TRADING_ENABLED in config.py."""
    symbol = trade.get("symbol")
    side = str(trade.get("side") or "").upper()
    entry = trade.get("entry_price")
    sl = trade.get("stop_loss")
    take_profits = trade.get("take_profits") or {}
    tp1 = take_profits.get("tp1")
    tp2 = take_profits.get("tp2")
    leverage = trade.get("leverage")
    # real trades (trade_manager.open_trade) never carry a top-level "margin"
    # field - it lives in risk_data.margin_used (see main.execute_open_action's
    # coin["risk_data"] assignment); demo trades (demo_trade_manager) do carry
    # a top-level "margin" - checking both keeps this formatter correct for
    # either store without needing to know which one produced `trade`.
    margin = trade.get("margin")
    if margin is None:
        margin = (trade.get("risk_data") or {}).get("margin_used")

    direction_emoji = "🟢" if side in ("LONG", "BUY") else "🔴"

    lines = [
        f"✅ <b>Відкрито позицію: {symbol}</b>",
        f"{direction_emoji} Сторона: <b>{side}</b>",
        f"💰 Маржа: <b>${margin:.2f}</b>" if isinstance(margin, (int, float)) else f"💰 Маржа: <b>{margin}</b>",
        f"⚙️ Плече: <b>{leverage}x</b>",
        f"🎯 Точка входу: <code>{entry}</code>",
        f"🛑 Стоп лосс: <code>{sl}</code>",
        f"🎯 Тейк профіт 1 ({TP_SPLIT_PCTS[0]}%): <code>{tp1}</code>",
        f"🏃 Тейк профіт 2 / раннер ({TP_SPLIT_PCTS[1]}%, трейлінг від {tp2}): <code>трейлінг-стоп</code>",
    ]
    return "\n".join(lines)


def get_updates(offset=None, timeout=10):
    url = f"https://api.telegram.org/bot{TOKEN}/getUpdates"
    timeout = max(int(timeout or 0), 0)
    params = {
        "timeout": timeout,
        "offset": offset,
        "allowed_updates": json.dumps(["callback_query", "message"]),
    }
    request_timeout = 2 if timeout == 0 else timeout + 5
    try:
        response = requests.get(url, params=params, timeout=request_timeout)
    except requests.RequestException as exc:
        print(f"Telegram getUpdates network error: {exc}")
        return []

    if not response.ok:
        print(f"Telegram getUpdates failed: {response.status_code} {response.text}")
        return []

    data = response.json()
    return data.get("result", []) if isinstance(data, dict) else []


def answer_callback_query(callback_query_id, text=None, show_alert=False):
    url = f"https://api.telegram.org/bot{TOKEN}/answerCallbackQuery"
    payload = {
        "callback_query_id": callback_query_id,
        "show_alert": str(show_alert).lower(),
    }
    if text:
        payload["text"] = text

    response = requests.post(url, data=payload, timeout=10)
    if not response.ok:
        print(f"Telegram answerCallbackQuery failed: {response.status_code} {response.text}")
    return response.ok


def parse_callback_data(callback_data):
    if not callback_data or "|" not in callback_data:
        return None, None
    action, token = callback_data.split("|", 1)
    return action, token


def make_inline_buttons(coin):
    payload = {
        "coin": {
            "symbol": coin.get("symbol"),
            "signal": coin.get("signal"),
            "entry": coin.get("entry"),
            "sl": coin.get("sl"),
            "tp1": coin.get("tp1"),
            "tp2": coin.get("tp2"),
            "tp3": coin.get("tp3"),
            "tp4": coin.get("tp4"),
            "leverage": coin.get("leverage"),
            "risk_data": coin.get("risk_data", {}),
            "signal_timestamp": coin.get("signal_timestamp"),
            "signal_entry_price": coin.get("entry"),
        }
    }
    token_open = register_callback_payload("open", payload)
    token_skip = register_callback_payload("skip", payload)

    return {
        "inline_keyboard": [
            [
                {"text": "Открыть позицию", "callback_data": f"open|{token_open}"},
                {"text": "Пропустить", "callback_data": f"skip|{token_skip}"},
            ]
        ]
    }


def make_control_buttons():
    """2026-08-27: manual pause/resume for new opens, real and demo controlled
    independently. No coin-specific payload, same plain-literal-callback_data
    pattern as make_stats_buttons - no register_callback_payload round-trip."""
    return {
        "inline_keyboard": [
            [
                {"text": "⏸ Зупинити нові (реал)", "callback_data": "pause_real"},
                {"text": "▶️ Відновити нові (реал)", "callback_data": "resume_real"},
            ],
            [
                {"text": "⏸ Зупинити нові (демо)", "callback_data": "pause_demo"},
                {"text": "▶️ Відновити нові (демо)", "callback_data": "resume_demo"},
            ],
        ]
    }


def make_close_position_button(symbol, book):
    """2026-08-30: attached to the implausible-runner-price alert (main.
    _maybe_alert_implausible_runner_price) so the user can close the flagged
    position in one tap instead of asking Claude to do it by hand every time.
    book: "real" | "demo" | "breakout_shadow" - tells main.process_callback_
    updates' close_position handler which store the position lives in (and
    whether it needs migrating into the general demo book on close, same as
    every other manual close this session)."""
    token = register_callback_payload("close_position", {"symbol": symbol, "book": book})
    return {
        "inline_keyboard": [
            [{"text": "❌ Закрити позицію", "callback_data": f"close_position|{token}"}]
        ]
    }


def make_stats_buttons():
    """No coin-specific payload to carry (unlike make_inline_buttons) - plain literal
    callback_data, no register_callback_payload/pending_actions.json round-trip needed."""
    return {
        "inline_keyboard": [
            [
                {"text": "📊 Demo", "callback_data": "stats_demo"},
                {"text": "📊 Реальний", "callback_data": "stats_real"},
            ]
        ]
    }


def send_message(text, reply_markup=None):
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    data = {
        "chat_id": CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    if reply_markup is not None:
        data["reply_markup"] = json.dumps(reply_markup, ensure_ascii=False)

    response = requests.post(
        url,
        data=data,
        timeout=10,
    )

    print(f"Telegram status: {response.status_code}")

    if not response.ok:
        print(response.text)

    return response.ok