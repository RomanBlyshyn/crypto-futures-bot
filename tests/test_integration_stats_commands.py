from unittest.mock import patch

from tests.testutil import IsolatedCwdTestCase

AUTHORIZED_CHAT_ID = 555

FAKE_STATS_BUTTONS = {"inline_keyboard": [[{"text": "Demo", "callback_data": "stats_demo"}, {"text": "Real", "callback_data": "stats_real"}]]}


def _message_update(update_id, chat_id, text):
    return {"update_id": update_id, "message": {"chat": {"id": chat_id}, "text": text}}


def _callback_update(update_id, chat_id, data, callback_id="cb1"):
    return {
        "update_id": update_id,
        "callback_query": {"id": callback_id, "data": data, "message": {"chat": {"id": chat_id}}},
    }


class StatsCommandAuthorizationTests(IsolatedCwdTestCase):
    def _run(self, updates):
        import main

        with patch.object(main, "CHAT_ID", str(AUTHORIZED_CHAT_ID)), \
             patch.object(main, "get_updates", return_value=updates), \
             patch.object(main, "send_message") as mock_send, \
             patch.object(main, "answer_callback_query") as mock_answer, \
             patch.object(main, "make_stats_buttons", return_value=FAKE_STATS_BUTTONS):
            main.process_callback_updates(executor=None, account_info={}, symbol_limits={}, update_offset=None)
        return mock_send, mock_answer

    def test_message_from_foreign_chat_is_ignored(self):
        mock_send, _ = self._run([_message_update(1, 999999, "/stats")])
        mock_send.assert_not_called()

    def test_message_from_authorized_chat_is_processed(self):
        mock_send, _ = self._run([_message_update(1, AUTHORIZED_CHAT_ID, "/stats trading")])
        mock_send.assert_called_once()

    def test_callback_from_foreign_chat_is_ignored(self):
        mock_send, mock_answer = self._run([_callback_update(1, 999999, "stats_demo")])
        mock_send.assert_not_called()
        mock_answer.assert_not_called()

    def test_callback_from_authorized_chat_is_processed(self):
        mock_send, mock_answer = self._run([_callback_update(1, AUTHORIZED_CHAT_ID, "stats_demo")])
        mock_send.assert_called_once()
        mock_answer.assert_called_once()


class StatsCommandDispatchTests(IsolatedCwdTestCase):
    def _run(self, text):
        import main

        with patch.object(main, "CHAT_ID", str(AUTHORIZED_CHAT_ID)), \
             patch.object(main, "get_updates", return_value=[_message_update(1, AUTHORIZED_CHAT_ID, text)]), \
             patch.object(main, "send_message") as mock_send, \
             patch.object(main, "make_stats_buttons", return_value=FAKE_STATS_BUTTONS), \
             patch.object(main, "_format_stats_message", return_value="REAL_STATS") as mock_real, \
             patch.object(main, "_format_demo_stats_message", return_value="DEMO_STATS") as mock_demo:
            main.process_callback_updates(executor=None, account_info={}, symbol_limits={}, update_offset=None)
        return mock_send, mock_real, mock_demo

    def test_bare_stats_sends_buttons_not_either_formatter(self):
        mock_send, mock_real, mock_demo = self._run("/stats")
        mock_send.assert_called_once()
        _, kwargs = mock_send.call_args
        self.assertEqual(kwargs.get("reply_markup"), FAKE_STATS_BUTTONS)
        mock_real.assert_not_called()
        mock_demo.assert_not_called()

    def test_stats_demo_sends_demo_formatter(self):
        mock_send, mock_real, mock_demo = self._run("/stats demo")
        mock_demo.assert_called_once()
        mock_real.assert_not_called()
        mock_send.assert_called_once_with("DEMO_STATS")

    def test_stats_trading_sends_real_formatter(self):
        mock_send, mock_real, mock_demo = self._run("/stats trading")
        mock_real.assert_called_once()
        mock_demo.assert_not_called()
        mock_send.assert_called_once_with("REAL_STATS")

    def test_stats_real_synonym_sends_real_formatter(self):
        mock_send, mock_real, mock_demo = self._run("/stats real")
        mock_real.assert_called_once()
        mock_send.assert_called_once_with("REAL_STATS")


class StatsButtonCallbackTests(IsolatedCwdTestCase):
    def _run(self, data):
        import main

        with patch.object(main, "CHAT_ID", str(AUTHORIZED_CHAT_ID)), \
             patch.object(main, "get_updates", return_value=[_callback_update(1, AUTHORIZED_CHAT_ID, data)]), \
             patch.object(main, "send_message") as mock_send, \
             patch.object(main, "answer_callback_query") as mock_answer, \
             patch.object(main, "_format_stats_message", return_value="REAL_STATS"), \
             patch.object(main, "_format_demo_stats_message", return_value="DEMO_STATS"):
            main.process_callback_updates(executor=None, account_info={}, symbol_limits={}, update_offset=None)
        return mock_send, mock_answer

    def test_stats_demo_button_sends_demo_stats(self):
        mock_send, mock_answer = self._run("stats_demo")
        mock_send.assert_called_once_with("DEMO_STATS")
        mock_answer.assert_called_once()

    def test_stats_real_button_sends_real_stats(self):
        mock_send, mock_answer = self._run("stats_real")
        mock_send.assert_called_once_with("REAL_STATS")


FAKE_CONTROL_BUTTONS = {"inline_keyboard": [
    [{"text": "⏸ реал", "callback_data": "pause_real"}, {"text": "▶️ реал", "callback_data": "resume_real"}],
    [{"text": "⏸ демо", "callback_data": "pause_demo"}, {"text": "▶️ демо", "callback_data": "resume_demo"}],
]}


class ControlCommandTests(IsolatedCwdTestCase):
    """2026-08-27: /control shows the manual pause/resume buttons that
    replaced the removed MAX_CONSECUTIVE_BOT_LOSSES auto-block - real and
    demo pause independently (real_trading_state / demo_trade_manager)."""

    def _run(self, text):
        import main

        with patch.object(main, "CHAT_ID", str(AUTHORIZED_CHAT_ID)), \
             patch.object(main, "get_updates", return_value=[_message_update(1, AUTHORIZED_CHAT_ID, text)]), \
             patch.object(main, "send_message") as mock_send, \
             patch.object(main, "make_control_buttons", return_value=FAKE_CONTROL_BUTTONS):
            main.process_callback_updates(executor=None, account_info={}, symbol_limits={}, update_offset=None)
        return mock_send

    def test_control_sends_buttons_with_current_state(self):
        import main
        import real_trading_state as rts

        rts.set_paused(True)
        mock_send = self._run("/control")
        mock_send.assert_called_once()
        (text,), kwargs = mock_send.call_args
        self.assertIn("зупинено", text)  # real shows paused
        self.assertIn("активно", text)  # demo shows not paused
        self.assertEqual(kwargs.get("reply_markup"), FAKE_CONTROL_BUTTONS)


class ControlButtonCallbackTests(IsolatedCwdTestCase):
    def _run(self, data):
        import main

        with patch.object(main, "CHAT_ID", str(AUTHORIZED_CHAT_ID)), \
             patch.object(main, "get_updates", return_value=[_callback_update(1, AUTHORIZED_CHAT_ID, data)]), \
             patch.object(main, "send_message") as mock_send, \
             patch.object(main, "answer_callback_query") as mock_answer:
            main.process_callback_updates(executor=None, account_info={}, symbol_limits={}, update_offset=None)
        return mock_send, mock_answer

    def test_pause_real_button_sets_flag_and_confirms(self):
        import real_trading_state as rts

        mock_send, mock_answer = self._run("pause_real")
        self.assertTrue(rts.is_paused())
        mock_send.assert_called_once()
        mock_answer.assert_called_once()

    def test_resume_real_button_clears_flag(self):
        import real_trading_state as rts

        rts.set_paused(True)
        self._run("resume_real")
        self.assertFalse(rts.is_paused())

    def test_pause_demo_button_sets_flag_independently_of_real(self):
        import demo_trade_manager as dtm
        import real_trading_state as rts

        self._run("pause_demo")
        self.assertTrue(dtm.is_paused())
        self.assertFalse(rts.is_paused())

    def test_resume_demo_button_clears_flag(self):
        import demo_trade_manager as dtm

        dtm.set_paused(True)
        self._run("resume_demo")
        self.assertFalse(dtm.is_paused())


if __name__ == "__main__":
    import unittest
    unittest.main()
