import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict

from bingx import BingX
from coin_memory import get_symbol_trust_score, get_trust_snapshot
from indicators import calculate
from market_profile import build_snapshot_metrics
import market_regime
import trade_selector

from config import (
    TIMEFRAME,
    CANDLE_LIMIT,
    MIN_CANDLES,
    THREADS,
    SIGNAL_DATA_MAX_MISSED_INTERVALS,
)

client = BingX()

MIN_BODY_TO_RANGE = 0.18

# Data-quality logging (2026-08-07 market-data-pipeline ТЗ, follow-up) - a per-symbol
# record of every scan attempt (latency, snapshot age, candle-vs-ticker diff, skip
# reason), persisted to DATA_QUALITY_LOG_FILE and aggregated into an end-of-cycle
# summary by scan(). Purely diagnostic - none of this feeds any trading decision
# (that would reintroduce the exact "ticker decides the signal" problem this ТЗ's
# earlier pass just removed); it exists so the previous stale-klines fix (bingx.py's
# reversed-candle-order bug) can be verified as actually working, going forward.
DATA_QUALITY_LOG_FILE = "data_quality_log.jsonl"
_quality_log_lock = threading.Lock()
_quality_log_records = []


def _extract_ticker_price_and_time(ticker_payload):
    """Best-effort live-ticker price + exchange-reported response time, for
    diagnostic logging only - never used to accept/reject a scan."""
    if not isinstance(ticker_payload, dict):
        return None, None
    price = None
    for key in ("lastPrice", "price", "markPrice", "close", "last"):
        if key in ticker_payload:
            try:
                candidate = float(ticker_payload.get(key))
            except (TypeError, ValueError):
                continue
            if candidate > 0:
                price = candidate
                break
    server_time = None
    for key in ("closeTime", "openTime", "time"):
        if key in ticker_payload:
            try:
                server_time = float(ticker_payload.get(key))
                break
            except (TypeError, ValueError):
                continue
    return price, server_time


def reset_data_quality_log() -> None:
    """Call once at the start of a scan cycle - scan() aggregates the end-of-cycle
    summary from this in-memory buffer; the on-disk .jsonl keeps accumulating across
    cycles/restarts for later inspection, it is never cleared."""
    with _quality_log_lock:
        _quality_log_records.clear()


def get_data_quality_records():
    with _quality_log_lock:
        return list(_quality_log_records)


# Size cap for the purely-diagnostic on-disk log. Nothing in the codebase ever
# reads this file back (scan() aggregates from the in-memory buffer above), so it
# had been growing without bound - it had reached 430MB. One generation is kept
# as DATA_QUALITY_LOG_FILE + ".1", so on-disk usage stays bounded at 2x the cap.
DATA_QUALITY_LOG_MAX_BYTES = int(os.getenv("DATA_QUALITY_LOG_MAX_BYTES", str(32 * 1024 * 1024)))


def _rotate_log_if_needed(path: str, max_bytes: int) -> None:
    """Rename `path` to `path + '.1'` once it grows past `max_bytes`, replacing any
    previous rotation. Best-effort: any failure leaves the log untouched."""
    if max_bytes <= 0:
        return
    try:
        if os.path.getsize(path) < max_bytes:
            return
    except OSError:
        return  # missing file - nothing to rotate
    try:
        os.replace(path, path + ".1")
    except OSError:
        pass  # rotation must never break scanning


def _append_data_quality_record(record: dict) -> None:
    with _quality_log_lock:
        _quality_log_records.append(record)
    try:
        _rotate_log_if_needed(DATA_QUALITY_LOG_FILE, DATA_QUALITY_LOG_MAX_BYTES)
        with open(DATA_QUALITY_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass  # logging must never break scanning


def summarize_data_quality(records=None) -> dict:
    records = records if records is not None else get_data_quality_records()
    total = len(records)
    skipped_reasons = [r.get("skip_reason") for r in records if r.get("skip_reason")]
    analyzed = total - len(skipped_reasons)
    latencies = [r["latency_ms"] for r in records if isinstance(r.get("latency_ms"), (int, float))]
    ages = [r["snapshot_age_seconds"] for r in records if isinstance(r.get("snapshot_age_seconds"), (int, float))]

    return {
        "scanned": total,
        "analyzed": analyzed,
        "skipped": len(skipped_reasons),
        "api_errors": sum(1 for reason in skipped_reasons if reason == "api_error"),
        "freshness_failures": sum(1 for reason in skipped_reasons if reason == "stale_candle"),
        "insufficient_history": sum(1 for reason in skipped_reasons if reason == "insufficient_history"),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else None,
        "max_latency_ms": round(max(latencies), 1) if latencies else None,
        "avg_snapshot_age_seconds": round(sum(ages) / len(ages), 1) if ages else None,
        "max_snapshot_age_seconds": round(max(ages), 1) if ages else None,
    }


def _clamp(value, low, high):
    return max(low, min(value, high))


def _timeframe_to_seconds(timeframe: str) -> int:
    tf = str(timeframe or "").strip().lower()
    try:
        if tf.endswith("m"):
            return int(tf[:-1]) * 60
        if tf.endswith("h"):
            return int(tf[:-1]) * 3600
        if tf.endswith("d"):
            return int(tf[:-1]) * 86400
    except (TypeError, ValueError):
        pass
    return 3600


TIMEFRAME_SECONDS = _timeframe_to_seconds(TIMEFRAME)


def _is_recent_closed_candle(candle_time_ms, now_ms=None):
    """ТЗ (2026-08-07 market-data-pipeline ТЗ, §5/§10): freshness is a timestamp
    question, not a price-comparison question - comparing a closed candle's price
    against a live (still-moving) ticker conflates two different kinds of data, and
    a real price move was never itself evidence of stale data (this is what
    incorrectly discarded legitimately volatile coins under the old check). A closed
    candle is fresh if its own close time (candle open + one interval) isn't older
    than a small number of missed intervals - generous enough to absorb normal scan
    latency/thread-pool queueing, tight enough to still catch genuinely stale/bad
    data from the exchange (the actual 2026-08-07 AAVE-USDT root cause turned out to
    be bingx.get_klines returning reverse-ordered candles, fixed at the source -
    this check is now a second, independent line of defense, not the primary fix)."""
    try:
        candle_time_ms = float(candle_time_ms)
    except (TypeError, ValueError):
        return True
    if candle_time_ms <= 0:
        return True
    now_ms = now_ms if now_ms is not None else time.time() * 1000
    close_time_ms = candle_time_ms + TIMEFRAME_SECONDS * 1000
    age_seconds = (now_ms - close_time_ms) / 1000.0
    max_age_seconds = TIMEFRAME_SECONDS * SIGNAL_DATA_MAX_MISSED_INTERVALS
    return age_seconds <= max_age_seconds


def _calc_market_quality(df, last, prev):
    high = float(last["high"])
    low = float(last["low"])
    open_price = float(last["open"])
    close_price = float(last["close"])

    candle_range = max(high - low, 1e-12)
    body = abs(close_price - open_price)
    upper_wick = max(high - max(open_price, close_price), 0.0)
    lower_wick = max(min(open_price, close_price) - low, 0.0)
    wick_sum = upper_wick + lower_wick

    body_to_range = body / candle_range
    wick_to_range = wick_sum / candle_range

    volume = float(last["volume"])
    vol_ma20 = float(last["vol_ma20"]) if float(last["vol_ma20"]) > 0 else 0.0
    volume_ratio = round(volume / vol_ma20, 2) if vol_ma20 else 0.0

    prev_close = float(prev["close"])
    jump_percent = abs(close_price - prev_close) / max(prev_close, 1e-12) * 100.0

    recent_high = float(df["high"].iloc[-12:-1].max())
    recent_low = float(df["low"].iloc[-12:-1].min())
    close_in_range = (close_price - recent_low) / max(recent_high - recent_low, 1e-12)

    manipulation_risk = 0
    if wick_to_range > 0.72:
        manipulation_risk += 35
    elif wick_to_range > 0.62:
        manipulation_risk += 20

    if body_to_range < MIN_BODY_TO_RANGE:
        manipulation_risk += 20

    if volume_ratio > 2.6 and jump_percent > 2.2:
        manipulation_risk += 25
    elif volume_ratio > 1.8 and jump_percent > 1.6:
        manipulation_risk += 15

    # Extreme close location with long wick can indicate stop hunts.
    if (close_in_range < 0.08 or close_in_range > 0.92) and wick_to_range > 0.65:
        manipulation_risk += 10

    return {
        "body_to_range": round(body_to_range, 4),
        "wick_to_range": round(wick_to_range, 4),
        "jump_percent": round(jump_percent, 4),
        "close_in_range": round(close_in_range, 4),
        "volume_ratio": volume_ratio,
        "manipulation_risk": int(_clamp(manipulation_risk, 0, 100)),
    }


def gather_coin_analysis(symbol, exchange_client=None):
    """Pure data-gathering step (no signal/confidence/entry decisions here) -
    fetches klines, runs indicators.calculate + market_profile.build_snapshot_metrics
    + the manipulation/candle-quality heuristics, and classifies the market regime.
    Returns (df, analysis_dict) or (None, None) on insufficient history. This is the
    "CoinAnalysis" the multi-strategy TradeSelector (trade_selector.select) consumes.
    Every exit path also appends a data-quality record (see DATA_QUALITY_LOG_FILE) -
    diagnostic only, never feeds back into any decision made here.
    """
    active_client = exchange_client or client

    request_started_at = time.time()
    try:
        candles = active_client.get_klines(symbol, TIMEFRAME, CANDLE_LIMIT)
    except Exception:
        _append_data_quality_record({
            "symbol": symbol,
            "timeframe": TIMEFRAME,
            "local_receive_time_ms": round(time.time() * 1000),
            "latency_ms": round((time.time() - request_started_at) * 1000, 1),
            "skip_reason": "api_error",
        })
        raise

    receive_time = time.time()
    latency_ms = round((receive_time - request_started_at) * 1000, 1)

    if len(candles) < MIN_CANDLES:
        _append_data_quality_record({
            "symbol": symbol,
            "timeframe": TIMEFRAME,
            "local_receive_time_ms": round(receive_time * 1000),
            "latency_ms": latency_ms,
            "skip_reason": "insufficient_history",
        })
        return None, None

    df = calculate(candles)

    last = df.iloc[-1]
    prev = df.iloc[-2]

    price = float(last["close"])
    atr_raw = float(last["atr"])
    atr_percent = atr_raw / price * 100 if price > 0 else 0.0

    candle_time = last.get("time")
    candle_close_time_ms = None
    snapshot_age_seconds = None
    if candle_time:
        try:
            candle_close_time_ms = float(candle_time) + TIMEFRAME_SECONDS * 1000
            snapshot_age_seconds = round((receive_time * 1000 - candle_close_time_ms) / 1000.0, 1)
        except (TypeError, ValueError):
            candle_close_time_ms = None

    is_fresh = _is_recent_closed_candle(candle_time, now_ms=receive_time * 1000)

    # Diagnostic-only live ticker read - never gates the scan (that would reintroduce
    # the exact "ticker decides the signal" problem the market-data-pipeline ТЗ
    # removed). Purely for the data-quality log's candle-vs-ticker comparison.
    ticker_price, exchange_server_time = None, None
    try:
        ticker_price, exchange_server_time = _extract_ticker_price_and_time(active_client.get_ticker(symbol))
    except Exception:
        pass
    price_diff_pct = round(abs(price - ticker_price) / ticker_price * 100.0, 3) if ticker_price else None

    skip_reason = None if is_fresh else "stale_candle"
    _append_data_quality_record({
        "symbol": symbol,
        "timeframe": TIMEFRAME,
        "candle_close_time_ms": candle_close_time_ms,
        "exchange_server_time_ms": exchange_server_time,
        "local_receive_time_ms": round(receive_time * 1000),
        "latency_ms": latency_ms,
        "snapshot_age_seconds": snapshot_age_seconds,
        "candle_close_price": price,
        "live_ticker_price": ticker_price,
        "price_diff_pct": price_diff_pct,
        "skip_reason": skip_reason,
    })

    if not is_fresh:
        print(f"Discarding scan for {symbol}: last closed candle is older than {SIGNAL_DATA_MAX_MISSED_INTERVALS} missed {TIMEFRAME} interval(s) - stale klines data")
        return None, None

    ema20 = float(last["ema20"])
    ema50 = float(last["ema50"])
    ema200 = float(last["ema200"])

    rsi = float(last["rsi"])
    macd = float(last["macd"])
    macd_signal = float(last["macd_signal"])
    macd_hist = float(last["macd_hist"])
    volume = float(last["volume"])
    vol_ma20 = float(last["vol_ma20"])
    volume_ratio = round(volume / vol_ma20, 2) if vol_ma20 else 0.0

    market_quality = _calc_market_quality(df, last, prev)

    # Additive fields (breakout/fake_breakout/retest/impulse/pullback/trend_lifetime/
    # price_speed/daily_range_percent/above_ema20 etc.) - built for the background
    # learning engine, reused here as-is for regime classification and any future
    # strategy module. Not part of the pre-refactor scan_symbol output, so collisions
    # with the exact-precision fields below are overwritten intentionally next.
    analysis = build_snapshot_metrics(df)
    analysis.update({
        "symbol": symbol,
        "price": price,
        "atr_raw": atr_raw,
        "atr_percent": round(atr_percent, 4),
        "ema20": ema20,
        "ema50": ema50,
        "ema200": ema200,
        "rsi": rsi,
        "macd": macd,
        "macd_signal": macd_signal,
        "macd_hist": macd_hist,
        "volume": volume,
        "vol_ma20": vol_ma20,
        "volume_ratio": volume_ratio,
        "manipulation_risk": market_quality["manipulation_risk"],
        "body_to_range": market_quality["body_to_range"],
        "wick_to_range": market_quality["wick_to_range"],
        "jump_percent": market_quality["jump_percent"],
    })

    if price > ema20 > ema50 > ema200:
        analysis["ema_trend"] = "BULL"
    elif price < ema20 < ema50 < ema200:
        analysis["ema_trend"] = "BEAR"
    else:
        analysis["ema_trend"] = "SIDE"

    analysis["market_regime"] = market_regime.classify_regime(analysis)

    # 2026-08-08 Positive Pattern Learning slice - cheap derived fields for the
    # entry_snapshot (both already computable from data gathered above, no new
    # API calls/indicators). distance_to_ema20_pct: how far price has stretched
    # from EMA20. range_position_pct: where price sits within the recent 20-candle
    # range (level_up/level_down from build_snapshot_metrics/detect_breakout) -
    # 0 = at the recent low, 100 = at the recent high. None early in a symbol's
    # history before detect_breakout has enough bars for a real range.
    analysis["distance_to_ema20_pct"] = round((price - ema20) / ema20 * 100.0, 4) if ema20 > 0 else 0.0
    level_up = analysis.get("level_up")
    level_down = analysis.get("level_down")
    if level_up is not None and level_down is not None and level_up > level_down:
        range_position = (price - level_down) / (level_up - level_down) * 100.0
        analysis["range_position_pct"] = round(max(0.0, min(100.0, range_position)), 2)
    else:
        analysis["range_position_pct"] = None

    return df, analysis


def _build_coin_dict(symbol: str, result: Dict[str, Any], analysis: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "symbol": symbol,
        "signal": result["signal"],
        "trend": result["trend"],
        "strength": result["strength"],
        "confidence": result["confidence"],
        "probability": result["probability"],
        "trust_score": analysis["trust_score"],
        "trust_adjustment": result["trust_adjustment"],
        # Additive (2026-08-07 core decision-flow fix) - makes the AI strategic
        # review's confidence nudge (previously invisible) inspectable/loggable.
        "ai_strategic_adjustment": result.get("ai_strategic_adjustment", 0.0),
        "price": round(analysis["price"], 6),
        "entry": result["entry"],
        "entry_min": result["entry_min"],
        "entry_max": result["entry_max"],
        "sl": result["sl"],
        "tp1": result["tp1"],
        "tp2": result["tp2"],
        "tp3": result["tp3"],
        "tp4": result["tp4"],
        "rr": result["rr"],
        "eta": result["eta"],
        "rsi": round(analysis["rsi"], 2),
        "atr": round(analysis["atr_percent"], 2),
        "volume": round(analysis["volume"], 2),
        "vol_ma20": round(analysis["vol_ma20"], 2),
        "volume_ratio": analysis["volume_ratio"],
        "volatility": round(analysis["atr_percent"], 2),
        "open_interest": None,
        "manipulation_risk": analysis["manipulation_risk"],
        "body_to_range": analysis["body_to_range"],
        "wick_to_range": analysis["wick_to_range"],
        "jump_percent": analysis["jump_percent"],
        "reason": result["reason"],
        # Additive (2026-08-06 multi-strategy refactor) - not read by any
        # pre-existing downstream code, safe to add.
        "strategy_id": result["strategy_id"],
        "market_regime": result["market_regime"],
        # Additive (2026-08-07 Final Score rewrite) - momentum component input.
        "macd_hist": round(analysis["macd_hist"], 6),
        # Additive (2026-08-08 entry-quality Phase 1) - already computed in
        # gather_coin_analysis but previously dropped before this return dict;
        # needed for the entry_snapshot captured at open time.
        "ema_trend": analysis.get("ema_trend"),
        # Additive (2026-08-08 Positive Pattern Learning slice).
        "distance_to_ema20_pct": analysis.get("distance_to_ema20_pct"),
        "range_position_pct": analysis.get("range_position_pct"),
    }


def _build_wait_coin_dict(symbol: str, df, analysis: Dict[str, Any]) -> Dict[str, Any]:
    """Research-only descriptor for a symbol the real pipeline discarded as WAIT
    (strategies/trend_following.analyze returns None for WAIT, by design, before
    trade_selector/scanner ever see a signal/confidence/reason to keep). This
    calls the same underlying calculate_score() analyze() itself calls - a pure,
    side-effect-free function - independently, purely so research_hook can see
    what the strategy actually computed instead of nothing. Never touches
    analyze()/trade_selector.select()'s real return value or contract."""
    from strategies import trend_following

    last = df.iloc[-1]
    prev = df.iloc[-2]
    signal, trend, strength, confidence, probability, reason = trend_following.calculate_score(
        analysis["price"], analysis["ema20"], analysis["ema50"], analysis["ema200"],
        analysis["rsi"], analysis["macd"], analysis["macd_signal"],
        last, prev, df, analysis["atr_percent"],
    )
    return {
        "symbol": symbol,
        "signal": signal,
        "trend": trend,
        "strength": strength,
        "confidence": confidence,
        "probability": probability,
        "price": round(analysis["price"], 6),
        "rsi": round(analysis["rsi"], 2),
        "atr_percent": round(analysis["atr_percent"], 2),
        "volume_ratio": analysis["volume_ratio"],
        "manipulation_risk": analysis["manipulation_risk"],
        "reason": reason,
        "market_regime": analysis.get("market_regime"),
        "macd_hist": round(analysis["macd_hist"], 6),
        "ema_trend": analysis.get("ema_trend"),
        "breakout_up": analysis.get("breakout_up"),
        "breakout_down": analysis.get("breakout_down"),
        "fake_breakout_up": analysis.get("fake_breakout_up"),
        "fake_breakout_down": analysis.get("fake_breakout_down"),
    }


def scan_symbol(symbol, trust_score=None, research_hook=None):
    try:
        df, analysis = gather_coin_analysis(symbol)
        if df is None:
            if research_hook is not None:
                try:
                    research_hook(symbol, "insufficient_data", None, None)
                except Exception as exc:
                    print(f"Research hook warning ({symbol}): {exc}")
            return None

        if trust_score is None:
            trust_score = get_symbol_trust_score(symbol)
        analysis["trust_score"] = int(trust_score)

        winner = trade_selector.select(df, analysis)
        if winner is None:
            if research_hook is not None:
                try:
                    wait_coin = _build_wait_coin_dict(symbol, df, analysis)
                    research_hook(symbol, "no_signal", analysis, wait_coin)
                except Exception as exc:
                    print(f"Research hook warning ({symbol}): {exc}")
            return None

        coin = _build_coin_dict(symbol, winner, analysis)
        if research_hook is not None:
            try:
                research_hook(symbol, "signal", analysis, coin)
            except Exception as exc:
                print(f"Research hook warning ({symbol}): {exc}")
        return coin

    except Exception as e:
        print(f"{symbol}: {e}")
        return None


def get_tradeable_symbols(exchange_client=None):
    active_client = exchange_client or client

    all_symbols = active_client.get_symbols()

    skip_prefixes = (
        "NCFX",
        "NCSK",
        "NCCO",
        "NCSI",
        "NCIN",
        "NCME",
    )

    symbols = []

    for item in all_symbols:

        symbol = item["symbol"]

        if not symbol.endswith("-USDT"):
            continue

        if symbol.startswith(skip_prefixes):
            continue

        symbols.append(symbol)

    return symbols


def scan(progress_callback=None, research_hook=None):
    """`research_hook`, when passed, is called for EVERY attempted symbol (not
    just ones that produce a LONG/SHORT signal) as `research_hook(symbol,
    status, analysis, coin)` where status is "insufficient_data"/"no_signal"/
    "signal" - purely additive, see scan_symbol's own docstring/comments.
    Omitting it (the default) leaves this function's behavior and return value
    byte-for-byte identical to before this hook existed."""

    reset_data_quality_log()

    symbols = get_tradeable_symbols()

    print(f"\nScanning {len(symbols)} symbols...\n")

    trust_snapshot = get_trust_snapshot()

    results = []

    with ThreadPoolExecutor(max_workers=THREADS) as executor:

        futures = {
            executor.submit(scan_symbol, symbol, trust_snapshot.get(symbol), research_hook): symbol
            for symbol in symbols
        }

        done = 0

        for future in as_completed(futures):

            done += 1

            symbol = futures[future]

            print(f"[{done}/{len(symbols)}] {symbol}")

            if progress_callback is not None:
                try:
                    progress_callback(done, len(symbols), symbol)
                except Exception as exc:
                    print(f"Progress callback warning: {exc}")

            result = future.result()

            if result is None:
                continue

            if result.get("signal") == "WAIT":
                continue

            results.append(result)

    results.sort(
        key=lambda x: (
            x["confidence"],
            x["probability"],
            x["rr"],
        ),
        reverse=True
    )
    print(f"\nЗнайдено сигналів: {len(results)}")

    quality = summarize_data_quality()
    print(
        "Data quality: "
        f"scanned={quality['scanned']} analyzed={quality['analyzed']} skipped={quality['skipped']} "
        f"api_errors={quality['api_errors']} freshness_failures={quality['freshness_failures']} "
        f"insufficient_history={quality['insufficient_history']}"
    )
    print(
        "Data quality latency/age: "
        f"avg_latency={quality['avg_latency_ms']}ms max_latency={quality['max_latency_ms']}ms "
        f"avg_snapshot_age={quality['avg_snapshot_age_seconds']}s max_snapshot_age={quality['max_snapshot_age_seconds']}s"
    )

    return results
