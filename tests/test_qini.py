"""
tests/test_qini.py
==================
Mandatory Unit Tests for Qini and AUUC metrics (Master Plan Final Section 9).

Tests:
  1. Qini giải tích: N = 100,000, 50% treated, tau ~ U(-0.1, 0.5), y ~ Bernoulli(0.1 + T*tau)
     -> Perfect model q_norm ≈ 0.05 (sai lệch ≤ 10%).
  2. Qini mất cân bằng: 85% treated (như Criteo), tau ~ U(0, 0.3)
     -> Perfect model q_norm ≈ 0.025; mô hình ngẫu nhiên gần 0.
  3. Qini ngẫu nhiên: Trung bình trên 20 seed nằm trong 4 SE của 0.
  4. Qini anti-model: score = -tau -> q âm.
  5. Quan hệ: q_norm = AUUC - ATE_hat / 2 (sai số < 1e-7).
"""

import unittest
import numpy as np
from src.causal.qini_auuc import compute_qini_curve, compute_qini_norm


class TestQiniAuuc(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(42)

    def test_qini_analytical_perfect_model(self):
        """
        Analytical Test 1:
          N = 100,000, 50% treated, tau ~ U(-0.1, 0.5), y ~ Bernoulli(0.1 + T*tau)
          The theoretical area of perfect ranking:
            tau is sorted descending from 0.5 to -0.1.
            q_norm ≈ 0.05 (within 10%).
        """
        N = 100_000
        T = self.rng.integers(0, 2, N)
        tau = self.rng.uniform(-0.1, 0.5, N)
        p = np.clip(0.1 + T * tau, 0.0, 1.0)
        y = self.rng.binomial(1, p)

        res_perf = compute_qini_curve(y, T, score=tau)
        q_norm_perf = res_perf["q_norm"]

        # Expect q_norm in [0.045, 0.055]
        self.assertGreater(q_norm_perf, 0.045, f"Perfect model q_norm too low: {q_norm_perf}")
        self.assertLess(q_norm_perf, 0.055, f"Perfect model q_norm too high: {q_norm_perf}")

    def test_qini_imbalanced_treatment(self):
        """
        Analytical Test 2:
          N = 100,000, 85% treated (Criteo benchmark), tau ~ U(0, 0.3)
          Perfect model gives q_norm ≈ 0.025; random model is close to 0.
        """
        N = 100_000
        T = self.rng.binomial(1, 0.85, N)
        tau = self.rng.uniform(0.0, 0.3, N)
        p = np.clip(0.05 + T * tau, 0.0, 1.0)
        y = self.rng.binomial(1, p)

        res_perf = compute_qini_curve(y, T, score=tau)
        res_rand = compute_qini_curve(y, T, score=self.rng.uniform(size=N))

        q_norm_perf = res_perf["q_norm"]
        q_norm_rand = res_rand["q_norm"]

        # Perfect model q_norm ≈ 0.025 (within [0.020, 0.030])
        self.assertGreater(q_norm_perf, 0.020, f"Imbalanced perfect q_norm too low: {q_norm_perf}")
        self.assertLess(q_norm_perf, 0.030, f"Imbalanced perfect q_norm too high: {q_norm_perf}")

        # Random model must be very close to 0
        self.assertLess(abs(q_norm_rand), 0.005, f"Random model q_norm not close to 0: {q_norm_rand}")

    def test_qini_random_model_20_seeds(self):
        """
        Analytical Test 3:
          Random model across 20 seeds must have mean within 4 standard errors of 0.
        """
        N = 100_000
        T = self.rng.integers(0, 2, N)
        tau = self.rng.uniform(-0.1, 0.5, N)
        p = np.clip(0.1 + T * tau, 0.0, 1.0)
        y = self.rng.binomial(1, p)

        rand_scores = []
        for s in range(20):
            seed_rng = np.random.default_rng(1000 + s)
            rand_score = seed_rng.uniform(size=N)
            q_n = compute_qini_norm(y, T, score=rand_score)
            rand_scores.append(q_n)

        mean_rand = float(np.mean(rand_scores))
        std_rand = float(np.std(rand_scores, ddof=1))
        se_rand = std_rand / np.sqrt(len(rand_scores))

        # Mean within 4 SEs of 0
        self.assertLess(
            abs(mean_rand), 4.0 * se_rand,
            f"Random mean {mean_rand:.6f} exceeds 4 SE ({4.0 * se_rand:.6f})"
        )

    def test_qini_anti_model(self):
        """
        Analytical Test 4:
          Anti-model (score = -tau) must yield a significantly negative q_norm.
        """
        N = 50_000
        T = self.rng.integers(0, 2, N)
        tau = self.rng.uniform(-0.1, 0.5, N)
        p = np.clip(0.1 + T * tau, 0.0, 1.0)
        y = self.rng.binomial(1, p)

        res_anti = compute_qini_curve(y, T, score=-tau)
        self.assertLess(res_anti["q_norm"], -0.03, f"Anti-model q_norm not sufficiently negative: {res_anti['q_norm']}")

    def test_exact_auuc_relationship(self):
        """
        Analytical Test 5:
          Exact identity: q_norm = AUUC - (ATE_hat / 2) must hold to float precision.
        """
        N = 20_000
        T = self.rng.binomial(1, 0.6, N)
        tau = self.rng.uniform(-0.2, 0.4, N)
        p = np.clip(0.1 + T * tau, 0.0, 1.0)
        y = self.rng.binomial(1, p)
        score = self.rng.normal(tau, 0.1, N)

        res = compute_qini_curve(y, T, score=score)
        expected_q_norm = res["auuc"] - (res["ate_hat"] / 2.0)
        self.assertAlmostEqual(
            res["q_norm"], expected_q_norm, places=7,
            msg="Identity q_norm = AUUC - ATE_hat/2 violated!"
        )


if __name__ == "__main__":
    unittest.main()
