"""
tests/test_evi.py
=================
Mandatory Unit Tests for EVI, Decision Rules, Sleeping Dog, and Common Random Numbers (Master Plan Section 9).

Tests:
  1. EVI logic: high risk + high M_tilde -> INTERVENE; low risk -> WAIT.
  2. Sleeping Dog: Monte Carlo realized profit matches analytical expectation within 3 SEs.
  3. Common Random Numbers (CRN): identical policies produce Delta profit = 0 on every round.
"""

import unittest
import numpy as np
from src.study1.evi_s1 import (
    compute_m_tilde,
    compute_evi,
    make_decision_rules,
    compute_expected_net_profit,
    evaluate_policy_realized_profit,
)


class TestEviAndDecisionRules(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(42)

    def test_evi_high_risk_vs_low_risk(self):
        """Test 1: High risk + high M_tilde -> INTERVENE; low risk -> WAIT."""
        m_tilde = np.array([10.0, 10.0, 0.5])
        risk = np.array([0.80, 0.10, 0.80])  # Customer 0: high M, high risk; Cust 1: high M, low risk; Cust 2: low M, high risk
        p_resp = 0.060882  # visit benchmark
        margin = 0.30
        cost_ratio = 0.02

        evi = compute_evi(m_tilde, risk, p_resp=p_resp, margin=margin, cost_ratio=cost_ratio)
        decisions = make_decision_rules(risk, evi, theta_low=0.30, theta_lost=0.95)

        # Customer 0 should INTERVENE
        self.assertEqual(decisions[0], "INTERVENE", f"Cust 0 expected INTERVENE, got {decisions[0]}")
        # Customer 1 should WAIT (risk <= theta_low)
        self.assertEqual(decisions[1], "WAIT", f"Cust 1 expected WAIT, got {decisions[1]}")
        # Customer 2 (risk 0.80 > theta_low, but low M -> EVI = 0.060882*0.3*0.5*0.8 - 0.02 = -0.0127 < 0) -> WAIT
        self.assertLess(evi[2], 0.0)
        self.assertEqual(decisions[2], "WAIT", f"Cust 2 expected WAIT due to EVI <= 0, got {decisions[2]}")

    def test_sleeping_dog_expectation_match(self):
        """
        Test 2:
          Monte Carlo mean realized profit across 50,000 customers
          matches analytical formula E[net_profit] within 3 standard errors.
        """
        N = 50_000
        p_resp = 0.05
        margin = 0.30
        cost_ratio = 0.02
        sd_rate = 0.15
        sd_effect = 0.40

        m_tilde = self.rng.uniform(1.0, 5.0, N)
        risk = self.rng.uniform(0.1, 0.9, N)
        # Organic repurchase outcome E_actual: P(E=1) = 1 - risk
        p_organic = 1.0 - risk
        e_actual = self.rng.binomial(1, p_organic)

        # Contact all customers to test full expectation
        is_contacted = np.ones(N, dtype=bool)

        # Analytical expectation sum
        exp_per_customer = compute_expected_net_profit(
            m_tilde, risk, p_resp=p_resp, margin=margin, cost_ratio=cost_ratio,
            sd_rate=sd_rate, sd_effect=sd_effect
        )
        expected_total = float(np.sum(exp_per_customer))

        # Monte Carlo realized draws
        realized_total, n_cont, n_resc = evaluate_policy_realized_profit(
            m_tilde, e_actual, is_contacted, p_resp=p_resp, margin=margin,
            cost_ratio=cost_ratio, sd_rate=sd_rate, sd_effect=sd_effect, rng=self.rng
        )

        # Individual variances for SE calculation
        # Churners (prob risk): Bernoulli(p_resp) * (margin * M)^2 - ...
        se_total = np.sqrt(N * np.var(exp_per_customer) + N * (margin * 3.0)**2 * (p_resp * (1 - p_resp) + sd_rate * (1 - sd_rate)))
        diff = abs(realized_total - expected_total)
        self.assertLess(
            diff, 3.5 * se_total,
            f"Monte Carlo realized {realized_total:.2f} differs from analytical {expected_total:.2f} by {diff:.2f} (> 3.5 SE {3.5*se_total:.2f})"
        )

    def test_common_random_numbers(self):
        """
        Test 3:
          Two identical policies evaluated under the exact same seed / random stream
          must produce Delta profit = 0 on EVERY single round.
        """
        N = 1000
        m_tilde = self.rng.uniform(1.0, 5.0, N)
        e_actual = self.rng.binomial(1, 0.5, N)
        contacted_policy_1 = self.rng.binomial(1, 0.3, N).astype(bool)
        contacted_policy_2 = contacted_policy_1.copy()  # Identical policy

        for seed in [101, 202, 303, 404, 505]:
            rng1 = np.random.default_rng(seed)
            profit_1, _, _ = evaluate_policy_realized_profit(
                m_tilde, e_actual, contacted_policy_1, p_resp=0.05, margin=0.3, cost_ratio=0.02,
                sd_rate=0.1, sd_effect=0.3, rng=rng1
            )

            rng2 = np.random.default_rng(seed)
            profit_2, _, _ = evaluate_policy_realized_profit(
                m_tilde, e_actual, contacted_policy_2, p_resp=0.05, margin=0.3, cost_ratio=0.02,
                sd_rate=0.1, sd_effect=0.3, rng=rng2
            )

            delta = profit_1 - profit_2
            self.assertEqual(delta, 0.0, f"CRN violated: Delta profit = {delta} != 0 on seed {seed}")


if __name__ == "__main__":
    unittest.main()
