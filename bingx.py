import concurrent.futures
import hmac
import hashlib
import os
import socket
import time
from pathlib import Path
from urllib.parse import quote_plus

import requests
from dotenv import load_dotenv

# 2026-08-22: belt-and-suspenders alongside the "Connection: close" fix below -
# a py-spy dump caught the main thread stuck inside ssl.read() past the
# per-request timeout requests/urllib3 were given, so that timeout alone
# wasn't reliably interrupting the blocking socket read on this host/Python
# version. A global socket default timeout is a second, independent backstop:
# even a socket opened by code that forgets/fails to pass its own timeout
# still can't block forever.
socket.setdefaulttimeout(30.0)

# 2026-08-22: the "Connection: close" header above didn't fix it either - a
# SECOND py-spy dump caught the exact same freeze (main thread stuck in
# ssl.py's read()) on a totally different endpoint (get_positions, not
# get_ticker), ruling out "stale pooled connection reused" as the cause.
# Both `timeout=` on the request and socket.setdefaulttimeout() are enforced
# *inside* the blocking read - if the interpreter/OS combination (Python
# 3.14.6 here) has a gap where that read doesn't reliably respect either,
# nothing at that layer can save it. This is the actually-reliable fix: run
# the request on a worker thread and bound *waiting for it* from the outside
# via Future.result(timeout=...), which the interpreter can enforce
# regardless of what the read() call itself is doing. A hang still leaks one
# worker thread (the stuck read never returns), but the caller gets an
# ordinary exception back and the bot keeps running instead of freezing.
_REQUEST_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=16, thread_name_prefix="bingx-http")


_ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH)


def _get_env_first(*names):
    for name in names:
        value = os.getenv(name)
        if value is None:
            continue
        cleaned = str(value).strip()
        if cleaned:
            return cleaned
    return None


def _normalize_credential(value):
    if value is None:
        return None
    cleaned = str(value).strip().strip('"').strip("'")
    if not cleaned:
        return None
    # Credential values copied from UI often contain accidental spaces/newlines.
    return "".join(ch for ch in cleaned if not ch.isspace())


DEFAULT_API_KEY = _normalize_credential(_get_env_first("BINGX_API_KEY", "\ufeffBINGX_API_KEY", "BINGX_APIKEY"))
DEFAULT_SECRET_KEY = _normalize_credential(_get_env_first("BINGX_SECRET_KEY", "\ufeffBINGX_SECRET_KEY", "BINGX_SECRET"))
DEFAULT_BASE_URL = os.getenv("BINGX_BASE_URL", "https://open-api.bingx.com")


class BingXError(Exception):
    pass


class BingXAPIError(BingXError):
    def __init__(self, code, message, payload=None):
        self.code = code
        self.message = message
        self.payload = payload
        super().__init__(f"BingX API error {code}: {message}")


def _safe_payload(payload):
    if not isinstance(payload, dict):
        return payload
    hidden = {"api_key", "signature"}
    return {k: ("***" if k in hidden else v) for k, v in payload.items()}


class BingX:
    # 2026-08-22: retries dropped from 3 to 2 - with the watchdog above, each
    # stuck attempt now costs up to timeout+5s instead of hanging forever,
    # but 3 retries still meant up to 45s wasted on ANY single call during
    # today's unusually frequent network stalls (confirmed live: reconcile's
    # per-symbol get_ticker calls were each eating the full retry budget one
    # after another). 2 retries keeps real resilience for order placement
    # (a genuinely transient blip still gets a second try) while capping the
    # worst case at 30s - the actual root cause of the stalls themselves is
    # still unresolved, this only bounds their cost.
    def __init__(self, api_key=None, secret_key=None, base_url=None, timeout=10, retries=2):
        self.api_key = api_key or DEFAULT_API_KEY
        self.secret_key = secret_key or DEFAULT_SECRET_KEY
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.timeout = timeout
        self.retries = retries

        if not self.api_key or not self.secret_key:
            raise ValueError("BINGX_API_KEY and BINGX_SECRET_KEY must be set in environment or .env")

        # 2026-08-22: went back and forth twice on this same line today - see
        # git-free history in the comments below, kept because the actual
        # live evidence matters more than either theory on its own:
        #   1st: shared Session -> reconcile's get_ticker froze the whole bot
        #        (main thread stuck in raw ssl.read(), no watchdog existed
        #        yet). Diagnosed as "reused a dead pooled connection".
        #   2nd: removed the shared Session entirely (fresh connection per
        #        call via requests.request()) - the SAME hang still happened
        #        (confirmed via py-spy on get_positions this time), so that
        #        diagnosis was wrong. Worse: with keep-alive gone, every one
        #        of the scan's concurrent calls now opens a brand new TLS
        #        handshake instead of reusing a warm pooled connection -
        #        plausibly *more* concurrent connection-open load, not less.
        # Back to a pooled, keep-alive Session (cheaper under the scan's
        # real concurrency), with the watchdog below as the actual fix - it
        # already proved it works: a py-spy dump confirmed the main thread
        # was waiting on Future.result(), not stuck in the raw socket read,
        # once it was in place. That's the one change staying regardless of
        # which connection-reuse theory is right.
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/json",
            "User-Agent": "CryptoBot/1.0",
        })

    def _canonical_signed_query(self, params):
        params = {k: v for k, v in (params or {}).items() if v is not None}
        timestamp = str(int(time.time() * 1000))

        # Match bingx-py behavior: sorted params, no URL-encoding in signing payload.
        signing_parts = []
        for key, value in sorted(params.items(), key=lambda kv: kv[0]):
            if not value:
                continue
            if isinstance(value, list):
                value_str = str(value).replace(" ", "")
            else:
                value_str = str(value)
            signing_parts.append(f"{key}={value_str}")

        signing_string = "&".join(signing_parts)
        if signing_string:
            signing_string = f"{signing_string}&timestamp={timestamp}"
        else:
            signing_string = f"timestamp={timestamp}"

        signature = hmac.new(
            self.secret_key.encode("utf-8"),
            signing_string.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

        # For HTTP URL query, encode keys/values but keep API punctuation readable.
        url_parts = []
        for part in signing_string.split("&"):
            key, value = part.split("=", 1)
            url_parts.append(f"{quote_plus(key)}={quote_plus(value)}")
        url_parts.append(f"signature={signature}")
        url_query = "&".join(url_parts)

        return signing_string, url_query, signature, timestamp

    def _normalize_response(self, response, *, request_context=None):
        response.raise_for_status()

        data = response.json()
        if isinstance(data, dict):
            if data.get("code") not in (0, "0", None):
                payload = data.copy()
                if request_context:
                    payload["_request"] = request_context
                raise BingXAPIError(data.get("code"), data.get("message") or data.get("msg") or data, payload)
            if data.get("success") is False:
                payload = data.copy()
                if request_context:
                    payload["_request"] = request_context
                raise BingXAPIError(data.get("code"), data.get("message") or data.get("msg") or "Request failed", payload)
            return data.get("data", data)

        return data

    def request(self, method, path, params=None, data=None, signed=False, timeout=None):
        url = f"{self.base_url}{path}"
        timeout = timeout or self.timeout
        params = params.copy() if params else {}
        method = method.upper()
        payload_data = data.copy() if isinstance(data, dict) else data
        headers = {}

        if signed and method in ("POST", "PUT", "DELETE") and isinstance(payload_data, dict):
            # For BingX trade APIs, signed params must include POST fields.
            for k, v in payload_data.items():
                if v is not None:
                    params[k] = v
            payload_data = None

        signing_string = None
        url_query = None
        signature = None
        timestamp = None
        if signed:
            signing_string, url_query, signature, timestamp = self._canonical_signed_query(params)
            headers["X-BX-APIKEY"] = self.api_key

            # Signed endpoints should carry params in the URL exactly as signed.
            url = f"{url}?{url_query}"
            params = None

        if payload_data is not None:
            headers["Content-Type"] = "application/json"

        for attempt in range(1, self.retries + 1):
            try:
                request_context = {
                    "method": method,
                    "path": path,
                    "params": _safe_payload(params if params is not None else {}),
                    "signed_query": _safe_payload(signing_string),
                    "url_query": _safe_payload(url_query),
                    "body": _safe_payload(payload_data) if isinstance(payload_data, dict) else payload_data,
                }
                future = _REQUEST_EXECUTOR.submit(
                    self.session.request,
                    method=method,
                    url=url,
                    params=params,
                    json=payload_data if payload_data is not None else None,
                    headers=headers or None,
                    timeout=timeout,
                )
                try:
                    # +5s buffer over the request's own timeout - this is the
                    # externally-enforced backstop, not the primary timeout.
                    response = future.result(timeout=timeout + 5)
                except concurrent.futures.TimeoutError as exc:
                    raise requests.Timeout(
                        f"{method} {path} did not return within {timeout + 5}s (external watchdog - "
                        "the underlying socket read may be stuck)"
                    ) from exc
                return self._normalize_response(response, request_context=request_context)
            except (requests.Timeout, requests.ConnectionError) as exc:
                if attempt == self.retries:
                    raise
                time.sleep(0.2 * attempt)
            except BingXAPIError:
                raise

    # Public API
    def get_symbols(self):
        return self.request("GET", "/openApi/swap/v2/quote/contracts")

    def get_ticker(self, symbol):
        return self.request(
            "GET",
            "/openApi/swap/v2/quote/ticker",
            params={"symbol": symbol},
        )

    def get_premium_index(self, symbol):
        """2026-08-30: funding-rate data - previously NOT wired up anywhere in this
        file (see the MRE comment in config.py). Confirmed live: nextFundingTime is
        the same fixed exchange-wide clock instant for every symbol checked (not
        offset from when any individual position opened), but fundingIntervalHours
        varies PER SYMBOL - BTC-USDT/ETH-USDT are 8h, but several of the smaller
        coins this bot actually trades (PROM-USDT, WOTAMALAILE-USDT) are 4h. Callers
        needing "time until the next funding settlement" must read nextFundingTime
        from this response, not assume a fixed offset from position-open time."""
        return self.request(
            "GET",
            "/openApi/swap/v2/quote/premiumIndex",
            params={"symbol": symbol},
        )

    def get_klines(self, symbol, interval="1h", limit=250):
        """2026-08-07 CRITICAL fix: BingX's v3 klines endpoint returns candles in
        DESCENDING time order (newest first, confirmed live) with the current,
        still-forming period as element 0 - every caller (scanner.gather_coin_analysis,
        market_profile.fetch_symbol_snapshot) fed this straight into indicators.calculate
        (pd.DataFrame(candles), no reordering), which assumes ascending chronological
        order for its rolling EMA/RSI/MACD/ATR windows. That made every "last"/"prev"
        candle actually the OLDEST fetched one (limit periods ago - ~250 hours/10.4 days
        on the 1h timeframe) and corrupted every rolling indicator computed on top of it.
        This is the most likely real root cause of the 2026-08-07 AAVE-USDT incident
        (stale entry/SL "from a week ago") that an earlier fix in this same file's
        history only partially band-aided with a price-deviation heuristic. Fixed once
        here, at the single real network choke point, rather than in every caller -
        sorts ascending by each candle's own "time" field (a no-op for any already-
        ascending, timestamp-less test double, since Python's sort is stable) and drops
        the most recent (still-forming, not yet closed) candle, so every caller now
        always receives fully-closed, chronologically-ordered candles."""
        raw = self.request(
            "GET",
            "/openApi/swap/v3/quote/klines",
            params={"symbol": symbol, "interval": interval, "limit": limit},
        )
        if not isinstance(raw, list) or len(raw) < 2:
            return raw
        closed = sorted(raw, key=lambda c: c.get("time", 0) if isinstance(c, dict) else 0)
        return closed[:-1]

    # Private API
    def get_balance(self, currency=None):
        params = {"currency": currency} if currency else {}
        return self.request(
            "GET",
            "/openApi/swap/v3/user/balance",
            params=params,
            signed=True,
        )

    def get_positions(self, symbol=None):
        params = {"symbol": symbol} if symbol else {}
        return self.request(
            "GET",
            "/openApi/swap/v2/user/positions",
            params=params,
            signed=True,
        )

    def get_open_orders(self, symbol=None):
        params = {"symbol": symbol} if symbol else {}
        return self.request(
            "GET",
            "/openApi/swap/v2/trade/openOrders",
            params=params,
            signed=True,
        )

    def get_order_history(self, symbol=None, start_time=None, end_time=None, limit=100):
        params = {
            "symbol": symbol,
            "startTime": start_time,
            "endTime": end_time,
            "limit": limit,
        }
        return self.request(
            "GET",
            "/openApi/swap/v3/private/order/history",
            params=params,
            signed=True,
        )

    def get_trade_history(self, symbol=None, start_time=None, end_time=None, limit=100):
        params = {
            "symbol": symbol,
            "startTime": start_time,
            "endTime": end_time,
            "limit": limit,
        }
        return self.request(
            "GET",
            "/openApi/swap/v3/private/trade/list",
            params=params,
            signed=True,
        )

    def place_order(
        self,
        symbol,
        side,
        order_type,
        quantity,
        price=None,
        leverage=None,
        position_mode="oneway",
        reduce_only=False,
        client_order_id=None,
        stop_loss=None,
        take_profit=None,
        working_type="MARK_PRICE",
    ):
        normalized_side = "BUY" if str(side).upper() in ("LONG", "BUY") else "SELL"
        normalized_order_type = str(order_type).upper()

        mode = str(position_mode).lower()
        is_oneway = mode in ("oneway", "one-way")
        position_side = "LONG" if normalized_side == "BUY" else "SHORT"

        payload = {
            "symbol": symbol,
            "side": normalized_side,
            "type": normalized_order_type,
            "quantity": quantity,
        }

        # Hedge mode requires positionSide. One-way may reject it.
        if not is_oneway:
            payload["positionSide"] = position_side

        if price is not None:
            payload["price"] = price

        if stop_loss is not None:
            payload["stopLoss"] = str(stop_loss)

        if take_profit is not None:
            payload["takeProfit"] = str(take_profit)

        if (stop_loss is not None or take_profit is not None) and working_type:
            payload["workingType"] = str(working_type).upper()

        if reduce_only:
            payload["reduceOnly"] = True
        if client_order_id is not None:
            payload["clientOrderId"] = client_order_id

        # BingX can be strict across account modes; retry with alternate positionSide forms on 109400.
        candidate_payloads = []

        if is_oneway:
            candidate_payloads.append(payload.copy())
            payload_with_both = payload.copy()
            payload_with_both["positionSide"] = "BOTH"
            candidate_payloads.append(payload_with_both)
            payload_with_side = payload.copy()
            payload_with_side["positionSide"] = position_side
            candidate_payloads.append(payload_with_side)
        else:
            payload_with_side = payload.copy()
            payload_with_side["positionSide"] = position_side
            candidate_payloads.append(payload_with_side)

        last_exc = None
        for candidate in candidate_payloads:
            try:
                return self.request(
                    "POST",
                    "/openApi/swap/v2/trade/order",
                    params={},
                    data=candidate,
                    signed=True,
                )
            except BingXAPIError as exc:
                last_exc = exc
                if exc.code not in (109400, "109400"):
                    raise

        if last_exc:
            raise last_exc

        raise BingXAPIError(109400, "Invalid parameters", {"_request": {"path": "/openApi/swap/v2/trade/order"}})

    def place_market_order(
        self,
        symbol,
        side,
        quantity,
        leverage=None,
        position_mode="oneway",
        reduce_only=False,
        client_order_id=None,
        stop_loss=None,
        take_profit=None,
        working_type="MARK_PRICE",
    ):
        return self.place_order(
            symbol=symbol,
            side=side,
            order_type="market",
            quantity=quantity,
            leverage=leverage,
            position_mode=position_mode,
            reduce_only=reduce_only,
            client_order_id=client_order_id,
            stop_loss=stop_loss,
            take_profit=take_profit,
            working_type=working_type,
        )

    def place_limit_order(
        self,
        symbol,
        side,
        price,
        quantity,
        leverage=None,
        position_mode="oneway",
        reduce_only=False,
        client_order_id=None,
    ):
        return self.place_order(
            symbol=symbol,
            side=side,
            order_type="limit",
            price=price,
            quantity=quantity,
            leverage=leverage,
            position_mode=position_mode,
            reduce_only=reduce_only,
            client_order_id=client_order_id,
        )

    def close_position(self, symbol, side, quantity, leverage=None):
        return self.place_market_order(
            symbol=symbol,
            side=side,
            quantity=quantity,
            leverage=leverage,
            reduce_only=True,
        )

    def place_stop_market_close(self, symbol, side, position_side, stop_price, quantity=None, working_type="MARK_PRICE"):
        base_payload = {
            "symbol": symbol,
            "side": side,
            "type": "STOP_MARKET",
            "positionSide": position_side,
            "stopPrice": stop_price,
            "workingType": str(working_type).upper(),
        }

        candidates = []
        payload = base_payload.copy()
        payload["closePosition"] = "true"
        candidates.append(payload)

        payload = base_payload.copy()
        payload["closePosition"] = True
        candidates.append(payload)

        if quantity is not None:
            payload = base_payload.copy()
            payload["closePosition"] = "true"
            payload["quantity"] = quantity
            candidates.append(payload)

            payload = base_payload.copy()
            payload["quantity"] = quantity
            candidates.append(payload)

        last_exc = None
        for candidate in candidates:
            try:
                return self.request(
                    "POST",
                    "/openApi/swap/v2/trade/order",
                    params={},
                    data=candidate,
                    signed=True,
                )
            except BingXAPIError as exc:
                last_exc = exc
                if exc.code not in (109400, "109400"):
                    raise

        if last_exc:
            raise last_exc

        raise BingXAPIError(109400, "Invalid parameters", {"_request": {"path": "/openApi/swap/v2/trade/order"}})

    def place_take_profit_market_close(self, symbol, side, position_side, stop_price, quantity=None, working_type="MARK_PRICE"):
        base_payload = {
            "symbol": symbol,
            "side": side,
            "type": "TAKE_PROFIT_MARKET",
            "positionSide": position_side,
            "stopPrice": stop_price,
            "workingType": str(working_type).upper(),
        }

        candidates = []
        payload = base_payload.copy()
        payload["closePosition"] = "true"
        candidates.append(payload)

        payload = base_payload.copy()
        payload["closePosition"] = True
        candidates.append(payload)

        if quantity is not None:
            payload = base_payload.copy()
            payload["closePosition"] = "true"
            payload["quantity"] = quantity
            candidates.append(payload)

            payload = base_payload.copy()
            payload["quantity"] = quantity
            candidates.append(payload)

        last_exc = None
        for candidate in candidates:
            try:
                return self.request(
                    "POST",
                    "/openApi/swap/v2/trade/order",
                    params={},
                    data=candidate,
                    signed=True,
                )
            except BingXAPIError as exc:
                last_exc = exc
                if exc.code not in (109400, "109400"):
                    raise

        if last_exc:
            raise last_exc

        raise BingXAPIError(109400, "Invalid parameters", {"_request": {"path": "/openApi/swap/v2/trade/order"}})

    def place_reduce_only_limit_close(self, symbol, side, position_side, price, quantity):
        base_payload = {
            "symbol": symbol,
            "side": side,
            "type": "LIMIT",
            "positionSide": position_side,
            "price": price,
            "quantity": quantity,
            "timeInForce": "GTC",
        }

        candidates = [
            base_payload.copy(),
            {**base_payload, "reduceOnly": True},
        ]

        last_exc = None
        for candidate in candidates:
            try:
                return self.request(
                    "POST",
                    "/openApi/swap/v2/trade/order",
                    params={},
                    data=candidate,
                    signed=True,
                )
            except BingXAPIError as exc:
                last_exc = exc
                if str(exc.code) not in ("109400", "110400"):
                    raise

        if last_exc:
            raise last_exc

        raise BingXAPIError(109400, "Invalid parameters", {"_request": {"path": "/openApi/swap/v2/trade/order"}})

    def place_market_partial_close(self, symbol, side, position_side, quantity):
        payload = {
            "symbol": symbol,
            "side": side,
            "type": "MARKET",
            "positionSide": position_side,
            "quantity": quantity,
        }
        return self.request(
            "POST",
            "/openApi/swap/v2/trade/order",
            params={},
            data=payload,
            signed=True,
        )

    def place_take_profit_trigger_close(
        self,
        symbol,
        side,
        position_side,
        stop_price,
        quantity,
        working_type="MARK_PRICE",
    ):
        candidates = [
            {
                "symbol": symbol,
                "side": side,
                "type": "TAKE_PROFIT",
                "positionSide": position_side,
                "quantity": quantity,
                "price": stop_price,
                "stopPrice": stop_price,
                "workingType": str(working_type).upper(),
                "timeInForce": "GTC",
            },
            {
                "symbol": symbol,
                "side": side,
                "type": "TAKE_PROFIT",
                "positionSide": position_side,
                "quantity": quantity,
                "stopPrice": stop_price,
                "workingType": str(working_type).upper(),
                "timeInForce": "GTC",
            },
        ]

        last_exc = None
        for payload in candidates:
            try:
                return self.request(
                    "POST",
                    "/openApi/swap/v2/trade/order",
                    params={},
                    data=payload,
                    signed=True,
                )
            except BingXAPIError as exc:
                last_exc = exc
                if str(exc.code) not in ("109400", "110400", "110407"):
                    raise

        if last_exc:
            raise last_exc

        raise BingXAPIError(109400, "Invalid parameters", {"_request": {"path": "/openApi/swap/v2/trade/order"}})

    def cancel_order(self, symbol, order_id=None, client_order_id=None):
        """2026-08-22: was POSTing to a v3 path ("/openApi/swap/v3/private/
        order/cancel") that doesn't exist on BingX's real API - confirmed live
        against the real account (error 100400 "this api is not exist") the
        first time a real trade's stop-loss needed replacing (auto-breakeven
        after TP1 on GALA-USDT), which cascaded into "SL order already
        exists" on the follow-up place call since the old one never actually
        got canceled. Every OTHER order-lifecycle endpoint in this class
        (place/openOrders/positions/leverage) uses v2 - single-order cancel
        is DELETE on the same v2 order path BingX uses for placement, per
        their documented Swap V2 API."""
        if order_id is None and client_order_id is None:
            raise ValueError("order_id or client_order_id is required to cancel an order")

        payload = {
            "symbol": symbol,
            "orderId": order_id,
            "clientOrderId": client_order_id,
        }

        return self.request(
            "DELETE",
            "/openApi/swap/v2/trade/order",
            params={},
            data=payload,
            signed=True,
        )

    def set_leverage(self, symbol, leverage, position_side=None):
        side_value = (position_side or "ALL").upper()
        if side_value not in ("LONG", "SHORT", "ALL"):
            side_value = "ALL"

        candidates = []
        seen = set()
        for side in ("ALL", side_value, "LONG", "SHORT"):
            if side in seen:
                continue
            seen.add(side)
            candidates.append({
                "symbol": symbol,
                "leverage": leverage,
                "side": side,
            })

        last_exc = None
        for payload in candidates:
            try:
                return self.request(
                    "POST",
                    "/openApi/swap/v2/trade/leverage",
                    params={},
                    data=payload,
                    signed=True,
                )
            except BingXAPIError as exc:
                last_exc = exc
                if isinstance(last_exc.payload, dict):
                    last_exc.payload["_candidate_side"] = payload.get("side")
                if exc.code not in (109400, "109400"):
                    raise

        if last_exc:
            raise last_exc

        raise BingXAPIError(109400, "Invalid parameters", {"_request": {"path": "/openApi/swap/v2/trade/leverage"}})
