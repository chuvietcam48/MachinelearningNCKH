"""
tests/test_learners.py
======================
Unit tests for causal learners (SLearner, TLearner, XLearner, DRLearner).
"""

import unittest
import numpy as np
from src.causal.learners import (
    instantiate_learner,
    fit_and_predict_oof,
    load_study2_config,
)


class TestCausalLearners(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.N = 1000
        self.D = 5
        self.X = self.rng.normal(0, 1, size=(self.N, self.D))
        self.T = self.rng.binomial(1, 0.5, size=self.N)
        # Treatment effect tau(X) = 0.05 + 0.1 * X[:, 0]
        self.true_tau = 0.05 + 0.1 * self.X[:, 0]
        p = np.clip(0.1 + 0.05 * self.X[:, 1] + self.T * self.true_tau, 0.0, 1.0)
        self.y = self.rng.binomial(1, p)

    def test_instantiate_learners(self):
        cfg = load_study2_config()
        for name in ["s_learner", "t_learner", "x_learner", "dr_learner"]:
            model = instantiate_learner(name, cfg=cfg)
            self.assertIsNotNone(model)

    def test_fit_and_predict_oof_s_learner(self):
        tau_hat = fit_and_predict_oof(
            self.X, self.y, self.T, learner_name="s_learner", n_splits=3
        )
        self.assertEqual(len(tau_hat), self.N)
        self.assertFalse(np.isnan(tau_hat).any())
        # Correlation with true tau should be positive
        corr = np.corrcoef(tau_hat, self.true_tau)[0, 1]
        self.assertGreater(corr, 0.2)

    def test_fit_and_predict_oof_t_learner(self):
        tau_hat = fit_and_predict_oof(
            self.X, self.y, self.T, learner_name="t_learner", n_splits=3
        )
        self.assertEqual(len(tau_hat), self.N)
        self.assertFalse(np.isnan(tau_hat).any())

    def test_fit_and_predict_oof_dr_learner(self):
        tau_hat = fit_and_predict_oof(
            self.X, self.y, self.T, learner_name="dr_learner", n_splits=3
        )
        self.assertEqual(len(tau_hat), self.N)
        self.assertFalse(np.isnan(tau_hat).any())


if __name__ == "__main__":
    unittest.main()
