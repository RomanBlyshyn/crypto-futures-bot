import importlib
import os
import shutil
import sys
import tempfile
import unittest

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)


class IsolatedCwdTestCase(unittest.TestCase):
    """Runs each test in a fresh temp directory so tests never touch the real
    bot's coin_memory.json / trade_log.json / active_trades.json / state.json,
    and reloads the modules under test so their module-level file-path/state
    caches don't leak between tests."""

    MODULES_TO_RELOAD = (
        "config",
        "coin_memory",
        "signal_manager",
        "trade_manager",
        "market_profile",
        "ai_recommendations",
        "market_regime",
        "risk_sizing",
        "structure_engine",
        "swing_structure",
        "candle_quality",
        "volume_context",
        "setup_engine",
        "setup_disagreement_observer",
        "correlation_engine",
        "btc_correlation_observer",
        "btc_lag_observer",
        "btc_trend_gate",
        "trading_calendar",
        "real_trading_state",
        "strategies.trend_following",
        "trade_selector",
        "scanner",
        "learning_engine",
        "demo_trade_manager",
        "breakout_shadow_manager",
        "demo_engine",
        "ai",
        "research_knowledge",
        "research_snapshot",
        "research_mode",
        "main",
    )

    def setUp(self):
        self._orig_cwd = os.getcwd()
        self._tmp_dir = tempfile.mkdtemp(prefix="crypto_bot_test_")
        os.chdir(self._tmp_dir)
        self._reload_modules()

    def tearDown(self):
        os.chdir(self._orig_cwd)
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def _reload_modules(self):
        for name in self.MODULES_TO_RELOAD:
            module = sys.modules.get(name)
            if module is not None:
                importlib.reload(module)
