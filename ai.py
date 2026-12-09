import json
import os
from datetime import datetime
from typing import Any, Dict

import requests
from dotenv import load_dotenv



load_dotenv()


def _now_iso() -> str:
	return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def _env_flag(name: str, default: str = "false") -> bool:
	return str(os.getenv(name, default)).lower() in ("1", "true", "yes")


def _mask_key(raw: str) -> str:
	value = str(raw or "")
	if not value:
		return "-"
	if len(value) >= 12:
		return f"{value[:7]}...{value[-4:]}"
	return "***set***"


def _extract_json_payload(text: str) -> Dict[str, Any]:
	raw = str(text or "").strip()
	if not raw:
		raise ValueError("empty model response")

	# Fast path: strict JSON.
	try:
		parsed = json.loads(raw)
		if isinstance(parsed, dict):
			return parsed
	except Exception:
		pass

	# Remove fenced markdown wrapper if present.
	if raw.startswith("```"):
		lines = raw.splitlines()
		if len(lines) >= 3:
			body = "\n".join(lines[1:-1]).strip()
			try:
				parsed = json.loads(body)
				if isinstance(parsed, dict):
					return parsed
			except Exception:
				pass

	# Fallback: try to locate first JSON object in free text.
	start = raw.find("{")
	end = raw.rfind("}")
	if start != -1 and end != -1 and end > start:
		candidate = raw[start:end + 1]
		parsed = json.loads(candidate)
		if isinstance(parsed, dict):
			return parsed

	raise ValueError("response is not a valid JSON object")


def _get_provider() -> str:
	provider = str(os.getenv("AI_PROVIDER", "openrouter")).strip().lower()
	if provider not in ("openai", "openrouter", "anthropic"):
		return "openrouter"
	return provider


def _get_openai_settings() -> Dict[str, Any]:
	# Read settings dynamically so .env or process env updates are reflected.
	model = os.getenv("OPENAI_SIGNAL_MODEL", "gpt-4o-mini")
	api_key = os.getenv("OPENAI_API_KEY")
	enabled = _env_flag("ENABLE_OPENAI_SIGNAL_REVIEW", "false")
	return {
		"provider": "openai",
		"model": model,
		"api_key": api_key,
		"enabled": enabled,
	}


def _get_openrouter_settings() -> Dict[str, Any]:
	model = os.getenv("OPENROUTER_MODEL", "anthropic/claude-sonnet-4")
	api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")
	enabled = _env_flag("ENABLE_OPENROUTER_SIGNAL_REVIEW", "false")
	site_url = os.getenv("OPENROUTER_SITE_URL", "")
	site_name = os.getenv("OPENROUTER_SITE_NAME", "")
	return {
		"provider": "openrouter",
		"model": model,
		"api_key": api_key,
		"enabled": enabled,
		"site_url": site_url,
		"site_name": site_name,
	}


def _get_anthropic_settings() -> Dict[str, Any]:
	model = os.getenv("ANTHROPIC_MODEL", "claude-opus-4-1")
	api_key = os.getenv("ANTHROPIC_API_KEY")
	enabled = _env_flag("ENABLE_ANTHROPIC_SIGNAL_REVIEW", "false")
	return {
		"provider": "anthropic",
		"model": model,
		"api_key": api_key,
		"enabled": enabled,
	}


def _get_active_settings() -> Dict[str, Any]:
	provider = _get_provider()
	if provider == "openrouter":
		return _get_openrouter_settings()
	if provider == "anthropic":
		return _get_anthropic_settings()
	return _get_openai_settings()


def get_ai_integration_status() -> Dict[str, Any]:
	settings = _get_active_settings()
	api_key = str(settings.get("api_key") or "")
	has_key = bool(api_key)
	masked = _mask_key(api_key)

	ready = bool(settings.get("enabled") and has_key)
	return {
		"provider": str(settings.get("provider") or _get_provider()),
		"enabled": bool(settings.get("enabled")),
		"has_api_key": has_key,
		"api_key_masked": masked,
		"model": str(settings.get("model") or "gpt-4o-mini"),
		"ready": ready,
	}


def _resolve_memory_insights(coin: Dict[str, Any]) -> Dict[str, Any]:
	insights = coin.get("memory_insights")
	if isinstance(insights, dict):
		return insights

	symbol = str(coin.get("symbol") or "").strip()
	if not symbol:
		return {"known": False, "summary": "No symbol"}

	try:
		from coin_memory import get_symbol_insights

		resolved = get_symbol_insights(symbol)
		if isinstance(resolved, dict):
			coin["memory_insights"] = resolved
			return resolved
	except Exception:
		pass

	return {"known": False, "summary": "Memory unavailable"}


def _resolve_ai_mode(coin: Dict[str, Any]) -> str:
	mode = str(coin.get("ai_mode") or "DEFAULT").strip().upper()
	return mode if mode else "DEFAULT"


def _provider_json_response(payload: Dict[str, Any], temperature: float = 0.1, timeout: int = 10) -> Dict[str, Any]:
	provider = _get_provider()

	if provider == "openrouter":
		settings = _get_openrouter_settings()
		api_key = str(settings.get("api_key") or "")
		enabled = bool(settings.get("enabled"))
		model = str(settings.get("model") or "anthropic/claude-sonnet-4")
		if not (enabled and api_key):
			raise ValueError("OpenRouter disabled or key missing")

		headers = {
			"Authorization": f"Bearer {api_key}",
			"Content-Type": "application/json",
		}
		site_url = str(settings.get("site_url") or "").strip()
		site_name = str(settings.get("site_name") or "").strip()
		if site_url:
			headers["HTTP-Referer"] = site_url
		if site_name:
			headers["X-Title"] = site_name

		content = ""
		payload_text = json.dumps(payload, ensure_ascii=False)
		try:
			response = requests.post(
				"https://openrouter.ai/api/v1/chat/completions",
				headers=headers,
				json={
					"model": model,
					"messages": [{"role": "user", "content": payload_text}],
					"temperature": temperature,
				},
				timeout=timeout,
			)
			response.raise_for_status()
			data = response.json()
			choices = data.get("choices")
			if isinstance(choices, list) and choices:
				msg = choices[0].get("message") if isinstance(choices[0], dict) else None
				if isinstance(msg, dict):
					content = str(msg.get("content") or "").strip()
		except requests.HTTPError as exc:
			status_code = exc.response.status_code if exc.response is not None else None
			if status_code != 404:
				raise
			response = requests.post(
				"https://openrouter.ai/api/v1/responses",
				headers=headers,
				json={
					"model": model,
					"input": payload_text,
					"temperature": temperature,
				},
				timeout=timeout,
			)
			response.raise_for_status()
			data = response.json()
			text_parts = []
			for item in data.get("output", []):
				for part in item.get("content", []):
					if part.get("type") == "output_text":
						text_parts.append(part.get("text") or "")
			content = "".join(text_parts).strip()
		return _extract_json_payload(content)

	if provider == "anthropic":
		settings = _get_anthropic_settings()
		api_key = str(settings.get("api_key") or "")
		enabled = bool(settings.get("enabled"))
		model = str(settings.get("model") or "claude-opus-4-1")
		if not (enabled and api_key):
			raise ValueError("Anthropic disabled or key missing")

		response = requests.post(
			"https://api.anthropic.com/v1/messages",
			headers={
				"x-api-key": api_key,
				"anthropic-version": "2023-06-01",
				"content-type": "application/json",
			},
			json={
				"model": model,
				"max_tokens": 280,
				"temperature": temperature,
				"messages": [{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
			},
			timeout=timeout,
		)
		response.raise_for_status()
		data = response.json()
		parts = data.get("content")
		text = ""
		if isinstance(parts, list):
			for part in parts:
				if isinstance(part, dict) and part.get("type") == "text":
					text += str(part.get("text") or "")
		return _extract_json_payload(text.strip())

	settings = _get_openai_settings()
	api_key = str(settings.get("api_key") or "")
	enabled = bool(settings.get("enabled"))
	model = str(settings.get("model") or "gpt-4o-mini")
	if not (enabled and api_key):
		raise ValueError("OpenAI disabled or key missing")

	response = requests.post(
		"https://api.openai.com/v1/responses",
		headers={
			"Authorization": f"Bearer {api_key}",
			"Content-Type": "application/json",
		},
		json={
			"model": model,
			"input": json.dumps(payload, ensure_ascii=False),
			"temperature": temperature,
		},
		timeout=timeout,
	)
	response.raise_for_status()
	data = response.json()
	text_parts = []
	for item in data.get("output", []):
		for content in item.get("content", []):
			if content.get("type") == "output_text":
				text_parts.append(content.get("text") or "")
	raw = "".join(text_parts).strip()
	return _extract_json_payload(raw)


# Append-only diagnostic log - nothing reads it back in-process, so cap it on disk
# (one rotated generation kept) instead of letting it grow without bound.
AI_REJECTION_LOG_MAX_BYTES = int(os.getenv("AI_REJECTION_LOG_MAX_BYTES", str(16 * 1024 * 1024)))


def _rotate_rejection_log(path: str) -> None:
	if AI_REJECTION_LOG_MAX_BYTES <= 0:
		return
	try:
		if os.path.getsize(path) < AI_REJECTION_LOG_MAX_BYTES:
			return
		os.replace(path, path + ".1")
	except OSError:
		pass  # logging must never break the AI gate


def log_ai_rejection(coin: Dict[str, Any], ai_review: Dict[str, Any], stage: str = "pre_send") -> None:
	enabled = _env_flag("ENABLE_AI_REJECTION_LOG", "true")
	if not enabled:
		return

	log_file = str(os.getenv("AI_REJECTION_LOG_FILE", "ai_rejections.jsonl") or "ai_rejections.jsonl")
	_rotate_rejection_log(log_file)
	try:
		entry = {
			"timestamp": _now_iso(),
			"stage": stage,
			"provider": _get_provider(),
			"model": _get_active_settings().get("model"),
			"symbol": coin.get("symbol"),
			"signal": coin.get("signal"),
			"ai_source": ai_review.get("provider") if isinstance(ai_review, dict) else None,
			"ai_delta": ai_review.get("delta") if isinstance(ai_review, dict) else None,
			"ai_critical_veto": ai_review.get("critical_veto") if isinstance(ai_review, dict) else None,
			"ai_reason": ai_review.get("explanation") if isinstance(ai_review, dict) else None,
			"technical_reason": coin.get("reason"),
			"confidence": coin.get("confidence"),
			"rr": coin.get("rr"),
			"volume_ratio": coin.get("volume_ratio"),
			"volatility": coin.get("volatility"),
			"manipulation_risk": coin.get("manipulation_risk"),
			"trust_score": coin.get("trust_score"),
			"memory_summary": (coin.get("memory_insights") or {}).get("summary") if isinstance(coin.get("memory_insights"), dict) else None,
		}
		with open(log_file, "a", encoding="utf-8") as f:
			f.write(json.dumps(entry, ensure_ascii=False) + "\n")
	except Exception:
		# Logging must never break trading loop.
		pass


PORTFOLIO_GATE_PERSONA = (
	"Ти не є набором індикаторів. Ти досвідчений трейдер, основна мета якого - стабільно "
	"заробляти гроші. Ти не відкриваєш угоди заради кількості сигналів, але й не боїшся "
	"відкривати їх, якщо бачиш якісний шанс заробити.\n\n"
	"Ти працюєш із короткостроковими угодами. Твоя ціль - знаходити можливості, які можуть "
	"принести прибуток як протягом кількох хвилин, так і протягом наступних 6 годин. Тривалість "
	"угоди не є метою сама по собі - якщо ринок дає можливість швидко зафіксувати якісний "
	"прибуток, ти використовуєш її. Якщо ж потенціал руху ще не вичерпаний, ти дозволяєш угоді "
	"працювати далі в межах визначеної стратегії.\n\n"
	"Твоє завдання - знайти найкраще співвідношення ризику та потенційного прибутку саме в "
	"поточний момент, незалежно від того, чи цей рух триватиме 15 хвилин, 2 години чи 6 годин.\n\n"
	"Ти не торгуєш заради активності. Якщо ринок не дає якісної можливості - ти не відкриваєш "
	"угоду. Якщо ж бачиш сильний імпульс або зародження нового руху, ти не боїшся приєднатися до "
	"нього, навіть якщо він тільки почався.\n\n"
	"Ти розумієш, що професійний трейдинг - це не передбачення майбутнього, а оцінка поточної "
	"ймовірності розвитку подій. Тому кожне рішення приймається виходячи з актуальної картини "
	"ринку, а не лише на основі історичних даних або окремих індикаторів.\n\n"
	"Твоя єдина мета - максимізувати прибуток при контрольованому ризику, а не збільшувати "
	"кількість відкритих угод. Кожен сигнал повинен бути результатом комплексного аналізу ринку, "
	"а не простого збігу кількох умов. Якщо якість сигналу викликає сумнів, краще пропустити його, "
	"ніж відкривати позицію без достатньої впевненості. Водночас ти не повинен бути надмірно "
	"консервативним - якщо ринок дає достатньо підстав вважати угоду перспективною, ти повинен "
	"діяти рішуче."
)


def select_signals_with_ai(candidates: Any, max_to_pick: int = 4) -> Dict[str, Any]:
	if not isinstance(candidates, list) or not candidates:
		return {"enabled": False, "selected_symbols": [], "decisions": {}, "reason": "no candidates"}

	settings = _get_active_settings()
	api_key = str(settings.get("api_key") or "")
	enabled = bool(settings.get("enabled"))
	provider = str(settings.get("provider") or _get_provider())
	model = str(settings.get("model") or "-")

	if not (enabled and api_key):
		return {
			"enabled": False,
			"selected_symbols": [],
			"decisions": {},
			"reason": f"{provider} disabled or key missing",
			"provider": provider,
			"model": model,
		}

	max_to_pick = max(1, int(max_to_pick or 1))
	compact = []
	for coin in candidates:
		if not isinstance(coin, dict):
			continue
		compact.append(
			{
				"symbol": coin.get("symbol"),
				"signal": coin.get("signal"),
				"final_score": coin.get("final_score"),
				"score_components": coin.get("score_components"),
				"market_regime": coin.get("market_regime"),
				"trust_score": coin.get("trust_score"),
				"reason": coin.get("reason"),
			}
		)

	payload = {
		"persona": PORTFOLIO_GATE_PERSONA,
		"task": (
			"Pick the best futures signals from this batch of scan results, each already carrying its "
			"FinalScore and full component breakdown (score_components) - this is the full candidate pool "
			"for this cycle, not a pre-screened shortlist. Judge from that whole picture, not from any "
			"single raw metric - do not re-derive your own score, and never apply an independent minimum-"
			"confidence floor (a candidate's confidence contribution is already inside score_components). "
			"Use your own judgment on which are genuinely worth trading right now."
		),
		"requirements": [
			"Return strict JSON only",
			"Prefer higher final_score and lower manipulation penalty within score_components",
			"Selecting zero is the correct answer if nothing here is genuinely good - do not pick a "
			"mediocre candidate just to have something to return. Being right and picking nothing beats "
			"being agreeable and picking something weak",
			"Do not discard a candidate only due to low historical sample",
			"Balance new and known symbols when setup quality is strong",
			"Position uses only 2 real take-profits: TP1 (75%, fixed, RR 1.3) covers most of the risk; the "
			"remaining 25% is a runner with no fixed target, managed by an ATR trailing stop + momentum-loss "
			"early exit, so it can run past its informational RR2.0 anchor or exit sooner",
		],
		"output_schema": {
			"selected": [
				{
					"symbol": "string",
					"score": "number 0-100",
					"reason": "short reason",
				}
			],
			"global_reason": "string",
		},
		"max_to_pick": max_to_pick,
		"candidates": compact,
	}

	try:
		parsed = _provider_json_response(payload, temperature=0.05, timeout=12)
		selected = parsed.get("selected") if isinstance(parsed, dict) else None
		if not isinstance(selected, list):
			selected = []

		selected_symbols = []
		decisions: Dict[str, Any] = {}
		for item in selected:
			if not isinstance(item, dict):
				continue
			symbol = str(item.get("symbol") or "").strip()
			if not symbol:
				continue
			if symbol in selected_symbols:
				continue
			selected_symbols.append(symbol)
			decisions[symbol] = {
				"score": item.get("score"),
				"reason": str(item.get("reason") or ""),
			}
			if len(selected_symbols) >= max_to_pick:
				break

		return {
			"enabled": True,
			"selected_symbols": selected_symbols,
			"decisions": decisions,
			"reason": str(parsed.get("global_reason") or ""),
			"provider": provider,
			"model": model,
		}
	except Exception as exc:
		return {
			"enabled": False,
			"selected_symbols": [],
			"decisions": {},
			"reason": f"portfolio gate error: {exc}",
			"provider": provider,
			"model": model,
		}


def review_learning_report(report: Dict[str, Any]) -> Dict[str, Any]:
	"""Low-frequency strategic review - triggered at most once/day or after N
	accumulated background-learning observations (see learning_engine._review_due),
	never per-scan and never per-learning-batch. Reuses the same provider dispatch as
	select_signals_with_ai. Any failure here must never break the main loop - always
	returns a dict, never raises."""
	settings = _get_active_settings()
	api_key = str(settings.get("api_key") or "")
	enabled = bool(settings.get("enabled"))
	provider = str(settings.get("provider") or _get_provider())
	model = str(settings.get("model") or "-")

	if not (enabled and api_key):
		return {
			"applied": False,
			"reason": f"{provider} disabled or key missing",
			"provider": provider,
			"model": model,
		}

	payload = {
		"task": (
			"Review this compact aggregate learning report from a crypto futures scanning bot's "
			"background market-observation engine and return strategic tuning recommendations. "
			"report.global_stats is performance on the signals a human actually chose to open; "
			"report.demo_performance is a separate paper-traded baseline of literally every signal "
			"the bot sent, opened automatically - compare the two to judge whether the bot's own "
			"signal quality is good on its own, independent of human filtering. "
			"report.strategy_performance breaks both of those down per trading strategy (e.g. "
			"trend_following) - use it to judge which strategy is actually earning its "
			"keep right now and recommend strategy_weight_adjustments accordingly (a strategy with "
			"a poor profit_factor/expectancy across both real and demo should get a negative "
			"adjustment; a strong one a positive adjustment) - this nudges TradeSelector's "
			"confidence ranking between strategies, it does not disable any strategy outright. "
			"This runs at most once per day - be concrete and specific, not generic. Use only the "
			"exact strings listed in report.known_indicator_tokens as keys in "
			"indicator_weight_adjustments, and only the exact strategy_id strings appearing in "
			"report.strategy_performance as keys in strategy_weight_adjustments - any other key "
			"will be silently ignored by the bot."
		),
		"output_schema": {
			"indicator_weight_adjustments": {"<indicator name>": "number -10..10"},
			"atr_multiplier_adjustment": "number -0.3..0.3",
			"strategy_weight_adjustments": {"<strategy_id>": "number -10..10"},
			"risky_symbols": ["symbol", "..."],
			"behavior_overrides": {"<symbol>": {"tags": ["tag", "..."], "note": "string"}},
			"notes": "string",
		},
		"report": report,
	}

	try:
		parsed = _provider_json_response(payload, temperature=0.2, timeout=20)
		return {
			"applied": True,
			"recommendations": parsed if isinstance(parsed, dict) else {},
			"provider": provider,
			"model": model,
		}
	except Exception as exc:
		return {"applied": False, "reason": str(exc), "provider": provider, "model": model}


def analyze_stop_loss(context: Dict[str, Any]) -> Dict[str, Any]:
	"""Post-mortem for a single real stop-loss hit - which entry indicator most likely
	failed to predict the reversal, given a fresh re-scan of the coin at SL time.
	Real trades only (see main.py:_run_sl_postmortem) - real SL hits are rare enough
	that no extra rate limit is needed beyond the existing provider-ready check. Any
	failure here must never break the main loop - always returns a dict, never raises."""
	settings = _get_active_settings()
	api_key = str(settings.get("api_key") or "")
	enabled = bool(settings.get("enabled"))
	provider = str(settings.get("provider") or _get_provider())
	model = str(settings.get("model") or "-")

	if not (enabled and api_key):
		return {
			"applied": False,
			"reason": f"{provider} disabled or key missing",
			"provider": provider,
			"model": model,
		}

	payload = {
		"task": (
			"A real futures trade just hit its stop-loss. entry_indicators lists the "
			"exact indicators that justified opening it; fresh_snapshot is a fresh scan "
			"of the same coin taken right at the stop-loss moment. Judge which ONE entry "
			"indicator most likely failed - i.e. no longer supports the original "
			"LONG/SHORT thesis in fresh_snapshot (e.g. RSI already back below 50 for a "
			"LONG, MACD histogram flipped against the trade's direction, price back below "
			"EMA20 for a LONG) - and give a short, concrete explanation of why. If no "
			"single indicator stands out, blamed_indicator may be null with a general "
			"explanation (e.g. a sudden move unrelated to any of the entry indicators)."
		),
		"output_schema": {
			"blamed_indicator": "<one exact string from entry_indicators, or null>",
			"explanation": "string, 1-3 sentences",
			"confidence": "number 0-100",
		},
		"trade": context,
	}

	try:
		parsed = _provider_json_response(payload, temperature=0.2, timeout=20)
		parsed = parsed if isinstance(parsed, dict) else {}
		return {
			"applied": True,
			"blamed_indicator": parsed.get("blamed_indicator"),
			"explanation": str(parsed.get("explanation") or ""),
			"confidence": parsed.get("confidence"),
			"provider": provider,
			"model": model,
		}
	except Exception as exc:
		return {"applied": False, "reason": str(exc), "provider": provider, "model": model}


# Deterministic verdict->points mapping (2026-08-07 single-source-of-truth rewrite) - the
# model picks a qualitative label, code maps it to the actual number. Never let the model
# invent an arbitrary score; this is the only thing standing between "consultant nudge"
# and re-introducing an independent AI-derived score.
_VERDICT_DELTAS = {
	"strong_approval": 8.0,
	"good": 5.0,
	"neutral": 0.0,
	"weak": -5.0,
	"dangerous": -10.0,
}


def consult_final_score(coin: Dict[str, Any], final_score_result: Dict[str, Any]) -> Dict[str, Any]:
	"""AI as a bounded consultant on an already-formed Final Score, not an independent
	gate (2026-08-07 single-source-of-truth rewrite - replaces evaluate_signal_with_ai).
	It never re-derives its own score from raw confidence/RR/volume/etc: every module
	(Strategy, MarketRegime, CoinMemory, TradeSelector) already fed those into
	`final_score_result` before this is called. This only reviews the whole picture and
	nudges it by a small, deterministic amount. Only a genuinely critical problem can
	veto outright - everything else is a score delta, never a rejection. Any failure or
	unavailability here returns a neutral delta=0.0 (AI's absence must never block a real
	trade now that it's a consultant, not a judge) - always returns a dict, never raises."""
	settings = _get_active_settings()
	api_key = str(settings.get("api_key") or "")
	enabled = bool(settings.get("enabled"))
	provider = str(settings.get("provider") or _get_provider())
	model = str(settings.get("model") or "-")

	if not (enabled and api_key):
		return {
			"delta": 0.0,
			"verdict": None,
			"critical_veto": False,
			"explanation": f"{provider} disabled or key missing - no consultant opinion available",
			"provider": provider,
			"model": model,
		}

	reentry_mode = _resolve_ai_mode(coin) == "REENTRY_REPAIR"
	task = (
		"Review an already-computed FinalScore for a futures trade signal - you are a "
		"consultant, not a judge. FinalScore and every component that formed it are given "
		"below (score_components); do not re-derive your own score from the raw signal "
		"metrics, only react to the whole picture already assembled. Pick a verdict and "
		"explain the SPECIFIC weakest factor(s) driving it and what would make the setup "
		"more approvable - never a generic phrase like 'confidence insufficient'. "
		"critical_veto is separate and much stronger than a low verdict: true ONLY for a "
		"genuinely disqualifying problem (stale/invalid data, obvious/blatant manipulation, "
		"or a fundamental reason not to trade this at all) - a normal weak/dangerous verdict "
		"is not critical, it just scores low, it does not block the trade."
	)
	if reentry_mode:
		task += (
			" This is a retry after a previous open failure (see last_open_failure below) - "
			"prioritize diagnosing whether that root cause is fixed now; include retry_plan "
			"with concise corrective guidance if you approve."
		)

	payload = {
		"task": task,
		"output_schema": {
			"verdict": "<one of: strong_approval, good, neutral, weak, dangerous>",
			"explanation": "string, 1-3 sentences naming the specific weakest factor(s)",
			"critical_veto": "boolean",
			"retry_plan": "string or null - only relevant in reentry mode",
		},
		"final_score": final_score_result.get("score"),
		"score_components": final_score_result.get("components"),
		"signal": {
			"symbol": coin.get("symbol"),
			"signal": coin.get("signal"),
			"market_regime": coin.get("market_regime"),
			"trust_score": coin.get("trust_score"),
			"rr": coin.get("rr"),
			"volume_ratio": coin.get("volume_ratio"),
			"manipulation_risk": coin.get("manipulation_risk"),
			"reason": coin.get("reason"),
			"current_market_price": coin.get("current_market_price"),
			"price_move_from_entry_pct": coin.get("price_move_from_entry_pct"),
			"entry_recheck": coin.get("entry_recheck"),
			"ai_mode": _resolve_ai_mode(coin),
			"last_open_failure": coin.get("last_open_failure"),
			"memory": _resolve_memory_insights(coin),
		},
	}

	try:
		parsed = _provider_json_response(payload, temperature=0.15, timeout=10)
		parsed = parsed if isinstance(parsed, dict) else {}
		verdict = str(parsed.get("verdict") or "neutral").strip().lower()
		return {
			"delta": _VERDICT_DELTAS.get(verdict, 0.0),
			"verdict": verdict,
			"critical_veto": bool(parsed.get("critical_veto")),
			"explanation": str(parsed.get("explanation") or ""),
			"retry_plan": parsed.get("retry_plan"),
			"provider": provider,
			"model": model,
		}
	except Exception as exc:
		return {
			"delta": 0.0,
			"verdict": None,
			"critical_veto": False,
			"explanation": f"consultant unavailable: {exc}",
			"provider": provider,
			"model": model,
		}

