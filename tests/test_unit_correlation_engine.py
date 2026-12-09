from tests.testutil import IsolatedCwdTestCase


class ComputeReturnsTests(IsolatedCwdTestCase):
    def test_simple_returns(self):
        import correlation_engine as ce

        returns = ce.compute_returns([100.0, 110.0, 99.0])
        self.assertAlmostEqual(returns[0], 0.10, places=6)
        self.assertAlmostEqual(returns[1], -0.10, places=6)

    def test_skips_non_positive_prev(self):
        import correlation_engine as ce

        returns = ce.compute_returns([0.0, 100.0, 110.0])
        self.assertEqual(len(returns), 1)
        self.assertAlmostEqual(returns[0], 0.10, places=6)


class PearsonCorrelationTests(IsolatedCwdTestCase):
    def test_perfectly_correlated_series(self):
        import correlation_engine as ce

        a = [0.01 * i for i in range(20)]
        b = [0.02 * i for i in range(20)]
        corr = ce.pearson_correlation(a, b)
        self.assertAlmostEqual(corr, 1.0, places=4)

    def test_perfectly_anticorrelated_series(self):
        import correlation_engine as ce

        a = [0.01 * i for i in range(20)]
        b = [-0.01 * i for i in range(20)]
        corr = ce.pearson_correlation(a, b)
        self.assertAlmostEqual(corr, -1.0, places=4)

    def test_none_when_too_few_points(self):
        import correlation_engine as ce

        self.assertIsNone(ce.pearson_correlation([0.01, 0.02], [0.01, 0.02]))

    def test_none_when_zero_variance(self):
        import correlation_engine as ce

        a = [0.0] * 20
        b = [0.01 * i for i in range(20)]
        self.assertIsNone(ce.pearson_correlation(a, b))


class ComputeBetaTests(IsolatedCwdTestCase):
    def test_beta_two_for_double_moves(self):
        import correlation_engine as ce

        ref = [0.01 * i for i in range(20)]
        sym = [0.02 * i for i in range(20)]
        beta = ce.compute_beta(sym, ref)
        self.assertAlmostEqual(beta, 2.0, places=3)

    def test_none_when_reference_flat(self):
        import correlation_engine as ce

        ref = [0.0] * 20
        sym = [0.01 * i for i in range(20)]
        self.assertIsNone(ce.compute_beta(sym, ref))


class ClassifyCorrelationTests(IsolatedCwdTestCase):
    def test_buckets(self):
        import correlation_engine as ce

        self.assertEqual(ce.classify_correlation(0.8), ce.CORRELATION_HIGH)
        self.assertEqual(ce.classify_correlation(0.4), ce.CORRELATION_MODERATE)
        self.assertEqual(ce.classify_correlation(0.1), ce.CORRELATION_LOW)
        self.assertEqual(ce.classify_correlation(-0.5), ce.CORRELATION_NEGATIVE)
        self.assertEqual(ce.classify_correlation(None), ce.CORRELATION_UNKNOWN)


class AnalyzeSymbolCorrelationTests(IsolatedCwdTestCase):
    def test_full_report_shape(self):
        import correlation_engine as ce

        n = 25
        btc = [50000.0 * (1.0 + 0.01 * i) for i in range(n)]
        eth = [3000.0 * (1.0 + 0.008 * i) for i in range(n)]
        sym = [1.0 * (1.0 + 0.015 * i) for i in range(n)]

        result = ce.analyze_symbol_correlation("TEST-USDT", sym, btc, eth)

        self.assertEqual(result["symbol"], "TEST-USDT")
        self.assertGreater(result["corr_btc"], 0.99)
        self.assertGreater(result["corr_eth"], 0.99)
        self.assertGreater(result["beta_btc"], 1.0)  # sym moves faster than btc
        self.assertEqual(result["classification_btc"], ce.CORRELATION_HIGH)
        self.assertEqual(result["n_periods"], n - 1)


if __name__ == "__main__":
    import unittest
    unittest.main()
