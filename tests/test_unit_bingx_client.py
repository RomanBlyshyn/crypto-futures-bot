from unittest.mock import MagicMock, patch

import unittest


def _fake_response(payload):
    resp = MagicMock()
    resp.raise_for_status = lambda: None
    resp.json = lambda: payload
    return resp


class CancelOrderEndpointTests(unittest.TestCase):
    """2026-08-22: regression coverage for a real, live-confirmed bug -
    cancel_order posted to a v3 path ("/openApi/swap/v3/private/order/cancel")
    that doesn't exist on BingX's real API (error 100400 "this api is not
    exist"), which silently broke every stop-loss replace (auto-breakeven
    after TP1, the runner's trailing-stop ratchet) for real trades - the old
    SL never actually got canceled, so the follow-up place always failed with
    "SL order already exists" too. No test ever caught this because every
    other test mocks TradeExecutor/FakeExecutor.cancel_order, never
    exercising bingx.BingX's own request construction."""

    def _client(self):
        import bingx
        return bingx.BingX(api_key="test-key", secret_key="test-secret")

    def test_cancel_order_uses_delete_on_the_v2_order_path(self):
        client = self._client()
        with patch.object(client.session, "request", return_value=_fake_response({"code": 0, "data": {}})) as mock_request:
            client.cancel_order(symbol="BTC-USDT", order_id="12345")

        mock_request.assert_called_once()
        call_kwargs = mock_request.call_args.kwargs
        self.assertEqual(call_kwargs["method"], "DELETE")
        self.assertIn("/openApi/swap/v2/trade/order", call_kwargs["url"])
        self.assertNotIn("v3/private/order/cancel", call_kwargs["url"])

    def test_cancel_order_signs_the_request(self):
        client = self._client()
        with patch.object(client.session, "request", return_value=_fake_response({"code": 0, "data": {}})) as mock_request:
            client.cancel_order(symbol="BTC-USDT", order_id="12345")

        call_kwargs = mock_request.call_args.kwargs
        self.assertIn("X-BX-APIKEY", call_kwargs["headers"])
        self.assertIn("signature=", call_kwargs["url"])

    def test_cancel_order_requires_an_id(self):
        client = self._client()
        with self.assertRaises(ValueError):
            client.cancel_order(symbol="BTC-USDT")


class ExternalWatchdogTimeoutTests(unittest.TestCase):
    """2026-08-22: found live via py-spy, twice, on two separate restarts -
    the main scan-driving thread got stuck inside ssl.read()/recv_into() on
    a get_ticker()/get_positions() call, well past the configured 10s
    timeout, freezing the whole bot (0 file writes for 20+ minutes both
    times). Neither `timeout=` on the request nor a global
    socket.setdefaulttimeout() can help once a read is already stuck *inside*
    itself - the request now runs on a worker thread so
    Future.result(timeout=...) can bound the *wait*, enforced by the
    interpreter from the outside regardless of what the stuck call is doing.
    Confirmed live: a py-spy dump after this fix showed the main thread
    waiting on Future.result(), not stuck in the raw socket read."""

    def _client(self):
        import bingx
        return bingx.BingX(api_key="test-key", secret_key="test-secret", timeout=1, retries=1)

    def test_a_call_that_never_returns_still_raises_within_the_watchdog_window(self):
        import threading
        import time as time_module

        import bingx

        client = self._client()
        release = threading.Event()

        def hangs_forever(*args, **kwargs):
            release.wait()  # simulates a stuck socket read that never returns
            return _fake_response({"code": 0, "data": {}})

        with patch.object(client.session, "request", side_effect=hangs_forever):
            start = time_module.time()
            with self.assertRaises(bingx.requests.Timeout):
                client.get_symbols()
            elapsed = time_module.time() - start

        release.set()  # let the leaked worker thread finish so it doesn't outlive the test
        # timeout=1 + 5s watchdog buffer = must return well under, say, 10s -
        # not hang for the test suite's own default timeout.
        self.assertLess(elapsed, 10.0)

    def test_a_normal_call_still_succeeds(self):
        client = self._client()
        with patch.object(client.session, "request", return_value=_fake_response({"code": 0, "data": {"ok": True}})):
            result = client.get_symbols()
        self.assertEqual(result, {"ok": True})


class GlobalSocketTimeoutBackstopTests(unittest.TestCase):
    def test_module_sets_a_global_socket_default_timeout(self):
        import socket

        import bingx  # noqa: F401 - importing applies the module-level side effect

        self.assertIsNotNone(socket.getdefaulttimeout())


if __name__ == "__main__":
    unittest.main()
