from tests.testutil import IsolatedCwdTestCase


class ShouldSendTests(IsolatedCwdTestCase):
    def test_first_send_always_allowed(self):
        import signal_manager as sm

        self.assertTrue(sm.should_send("BTC-USDT", "LONG"))

    def test_immediate_resend_same_signal_blocked(self):
        import signal_manager as sm

        self.assertTrue(sm.should_send("BTC-USDT", "LONG"))
        self.assertFalse(sm.should_send("BTC-USDT", "LONG"))

    def test_opposite_signal_not_blocked_by_cooldown(self):
        import signal_manager as sm

        self.assertTrue(sm.should_send("BTC-USDT", "LONG"))
        self.assertTrue(sm.should_send("BTC-USDT", "SHORT"))

    def test_reset_symbol_clears_cooldown(self):
        import signal_manager as sm

        self.assertTrue(sm.should_send("BTC-USDT", "LONG"))
        sm.reset_symbol("BTC-USDT")
        self.assertTrue(sm.should_send("BTC-USDT", "LONG"))


class FreshOpportunityBypassTests(IsolatedCwdTestCase):
    def test_resend_blocked_when_entry_barely_moved(self):
        import signal_manager as sm

        self.assertTrue(sm.should_send("BTC-USDT", "LONG", entry=100.0, rr=2.0))
        # 0.2% move - same stale setup, still blocked by cooldown.
        self.assertFalse(sm.should_send("BTC-USDT", "LONG", entry=100.2, rr=2.05))

    def test_resend_allowed_when_entry_moved_enough(self):
        import signal_manager as sm

        self.assertTrue(sm.should_send("BTC-USDT", "LONG", entry=100.0, rr=2.0))
        # >= SIGNAL_RESEND_MIN_ENTRY_MOVE_PCT (1.0%) away - genuinely new entry/profit picture.
        self.assertTrue(sm.should_send("BTC-USDT", "LONG", entry=101.5, rr=2.3))

    def test_resend_still_blocked_without_entry_data(self):
        import signal_manager as sm

        self.assertTrue(sm.should_send("BTC-USDT", "LONG", entry=100.0, rr=2.0))
        self.assertFalse(sm.should_send("BTC-USDT", "LONG"))

    def test_bypass_updates_stored_entry_for_next_comparison(self):
        import signal_manager as sm

        self.assertTrue(sm.should_send("BTC-USDT", "LONG", entry=100.0, rr=2.0))
        self.assertTrue(sm.should_send("BTC-USDT", "LONG", entry=102.0, rr=2.3))
        # Only 0.3% past the new baseline (102.0) - blocked again until it moves enough from *there*.
        self.assertFalse(sm.should_send("BTC-USDT", "LONG", entry=102.3, rr=2.31))


if __name__ == "__main__":
    import unittest
    unittest.main()
