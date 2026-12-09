from datetime import datetime, timezone

from tests.testutil import IsolatedCwdTestCase


class IsWeekendTradingClosedTests(IsolatedCwdTestCase):
    def test_friday_before_close_is_open(self):
        import trading_calendar as tc

        # 2026-08-21 is a Friday; 16:00 ET in August is EDT (UTC-4) -> 20:00 UTC.
        now = datetime(2026, 8, 21, 19, 59, tzinfo=timezone.utc)
        self.assertFalse(tc.is_weekend_trading_closed(now))

    def test_friday_at_close_is_closed(self):
        import trading_calendar as tc

        now = datetime(2026, 8, 21, 20, 0, tzinfo=timezone.utc)
        self.assertTrue(tc.is_weekend_trading_closed(now))

    def test_friday_late_evening_is_closed(self):
        import trading_calendar as tc

        now = datetime(2026, 8, 21, 23, 30, tzinfo=timezone.utc)
        self.assertTrue(tc.is_weekend_trading_closed(now))

    def test_saturday_is_closed(self):
        import trading_calendar as tc

        now = datetime(2026, 8, 22, 12, 0, tzinfo=timezone.utc)
        self.assertTrue(tc.is_weekend_trading_closed(now))

    def test_sunday_is_closed(self):
        import trading_calendar as tc

        now = datetime(2026, 8, 23, 12, 0, tzinfo=timezone.utc)
        self.assertTrue(tc.is_weekend_trading_closed(now))

    def test_monday_before_open_is_closed(self):
        import trading_calendar as tc

        # 2026-08-24 is a Monday; 09:30 ET in August is EDT (UTC-4) -> 13:30 UTC.
        now = datetime(2026, 8, 24, 13, 29, tzinfo=timezone.utc)
        self.assertTrue(tc.is_weekend_trading_closed(now))

    def test_monday_at_open_is_open(self):
        import trading_calendar as tc

        now = datetime(2026, 8, 24, 13, 30, tzinfo=timezone.utc)
        self.assertFalse(tc.is_weekend_trading_closed(now))

    def test_midweek_is_open(self):
        import trading_calendar as tc

        # 2026-08-19 is a Wednesday.
        now = datetime(2026, 8, 19, 12, 0, tzinfo=timezone.utc)
        self.assertFalse(tc.is_weekend_trading_closed(now))

    def test_naive_datetime_treated_as_utc(self):
        import trading_calendar as tc

        now = datetime(2026, 8, 22, 12, 0)  # Saturday, no tzinfo
        self.assertTrue(tc.is_weekend_trading_closed(now))

    def test_dst_boundary_winter_friday_close_is_5pm_utc_not_4pm(self):
        """January is EST (UTC-5), not EDT (UTC-4) - 16:00 ET -> 21:00 UTC, one
        hour later than the August case above. Confirms ZoneInfo is actually
        doing the DST conversion, not a hardcoded offset."""
        import trading_calendar as tc

        # 2026-01-16 is a Friday.
        self.assertFalse(tc.is_weekend_trading_closed(datetime(2026, 1, 16, 20, 59, tzinfo=timezone.utc)))
        self.assertTrue(tc.is_weekend_trading_closed(datetime(2026, 1, 16, 21, 0, tzinfo=timezone.utc)))

    def test_dst_boundary_winter_monday_open_is_230pm_utc_not_130pm(self):
        import trading_calendar as tc

        # 2026-01-19 is a Monday.
        self.assertTrue(tc.is_weekend_trading_closed(datetime(2026, 1, 19, 14, 29, tzinfo=timezone.utc)))
        self.assertFalse(tc.is_weekend_trading_closed(datetime(2026, 1, 19, 14, 30, tzinfo=timezone.utc)))


class CheckTransitionTests(IsolatedCwdTestCase):
    def test_first_call_ever_returns_none_even_if_closed(self):
        import trading_calendar as tc

        saturday = datetime(2026, 8, 22, 12, 0, tzinfo=timezone.utc)
        self.assertIsNone(tc.check_transition(saturday))

    def test_first_call_still_persists_state_for_next_comparison(self):
        import trading_calendar as tc

        saturday = datetime(2026, 8, 22, 12, 0, tzinfo=timezone.utc)
        tc.check_transition(saturday)
        # No change from the persisted "closed" state -> still None.
        later_saturday = datetime(2026, 8, 22, 18, 0, tzinfo=timezone.utc)
        self.assertIsNone(tc.check_transition(later_saturday))

    def test_open_to_closed_transition_detected(self):
        import trading_calendar as tc

        friday_before = datetime(2026, 8, 21, 19, 0, tzinfo=timezone.utc)
        tc.check_transition(friday_before)  # seeds state as "open", returns None

        friday_after = datetime(2026, 8, 21, 20, 30, tzinfo=timezone.utc)
        self.assertEqual(tc.check_transition(friday_after), "closed")

    def test_closed_to_open_transition_detected(self):
        import trading_calendar as tc

        sunday = datetime(2026, 8, 23, 12, 0, tzinfo=timezone.utc)
        tc.check_transition(sunday)  # seeds state as "closed", returns None

        monday_after_open = datetime(2026, 8, 24, 14, 0, tzinfo=timezone.utc)
        self.assertEqual(tc.check_transition(monday_after_open), "open")

    def test_no_repeated_alert_while_still_closed(self):
        import trading_calendar as tc

        friday_before = datetime(2026, 8, 21, 19, 0, tzinfo=timezone.utc)
        tc.check_transition(friday_before)
        friday_after = datetime(2026, 8, 21, 20, 30, tzinfo=timezone.utc)
        self.assertEqual(tc.check_transition(friday_after), "closed")

        saturday = datetime(2026, 8, 22, 12, 0, tzinfo=timezone.utc)
        self.assertIsNone(tc.check_transition(saturday))


if __name__ == "__main__":
    import unittest
    unittest.main()
