from tests.testutil import IsolatedCwdTestCase


class LoadSaveStateTests(IsolatedCwdTestCase):
    def test_defaults_when_no_file_exists(self):
        import real_trading_state as rts

        state = rts.load_state()
        self.assertIsNone(state["starting_deposit"])

    def test_save_and_load_round_trips(self):
        import real_trading_state as rts

        rts.save_state({"starting_deposit": 123.45})
        self.assertEqual(rts.load_state()["starting_deposit"], 123.45)


class CaptureStartingDepositTests(IsolatedCwdTestCase):
    """2026-08-23: the drawdown circuit breaker that used to live in this
    module (10% loss from the starting deposit auto-paused new real opens,
    with a Telegram "Продовжити" button to clear it) was removed per explicit
    user request - they judged the fixed-starting-deposit 10% threshold not
    correct and asked for the mechanism gone entirely, not adjusted. Only the
    starting_deposit capture survives, since /stats real's ROI% display
    depends on it independently of the removed pause."""

    def test_first_call_captures_starting_deposit(self):
        import real_trading_state as rts

        rts.capture_starting_deposit(100.0)
        self.assertEqual(rts.load_state()["starting_deposit"], 100.0)

    def test_does_not_overwrite_once_captured(self):
        import real_trading_state as rts

        rts.capture_starting_deposit(100.0)
        rts.capture_starting_deposit(50.0)  # a later, much lower balance
        self.assertEqual(rts.load_state()["starting_deposit"], 100.0)

    def test_zero_or_none_balance_is_ignored(self):
        import real_trading_state as rts

        rts.capture_starting_deposit(0.0)
        rts.capture_starting_deposit(None)
        self.assertIsNone(rts.load_state()["starting_deposit"])

    def test_no_automatic_drawdown_trigger_remains(self):
        """Regression guard: a large drawdown must never again AUTOMATICALLY
        halt new real opens - capturing/observing a big balance drop through
        capture_starting_deposit must never itself flip is_paused. There is
        no check_drawdown-style function anymore (see PauseResumeTests below
        for the mechanism that replaced it: a fully manual toggle)."""
        import real_trading_state as rts

        rts.capture_starting_deposit(100.0)
        rts.capture_starting_deposit(50.0)  # a 50% "drawdown" relative to start

        self.assertFalse(rts.is_paused())
        self.assertFalse(hasattr(rts, "check_drawdown"))
        self.assertFalse(hasattr(rts, "pause_reason"))


class PauseResumeTests(IsolatedCwdTestCase):
    """2026-08-27: replaces the removed MAX_CONSECUTIVE_BOT_LOSSES auto-block
    (main.py's _safety_guard_status) - a fully manual pause the user toggles
    via Telegram ("Зупинити нові позиції (реал)" / "Відновити нові позиції
    (реал)" buttons), no automatic trigger of any kind."""

    def test_defaults_to_not_paused(self):
        import real_trading_state as rts

        self.assertFalse(rts.is_paused())

    def test_set_paused_true_then_false_round_trips(self):
        import real_trading_state as rts

        rts.set_paused(True)
        self.assertTrue(rts.is_paused())
        rts.set_paused(False)
        self.assertFalse(rts.is_paused())

    def test_pause_persists_independently_of_starting_deposit(self):
        import real_trading_state as rts

        rts.capture_starting_deposit(100.0)
        rts.set_paused(True)
        self.assertTrue(rts.is_paused())
        self.assertEqual(rts.load_state()["starting_deposit"], 100.0)


if __name__ == "__main__":
    import unittest
    unittest.main()
