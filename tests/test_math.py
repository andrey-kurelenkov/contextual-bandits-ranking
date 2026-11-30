from __future__ import annotations

import numpy as np

from src.bandits import SharedLinUCB
from src.environment import SearchRankingEnv
from src.ope import estimate_doubly_robust, estimate_ips, fit_reward_model


def test_sherman_morrison_matches_exact_inverse() -> None:
    rng = np.random.default_rng(0)
    d = 10
    lam = 1.5
    bandit = SharedLinUCB(n_features=d, l2_reg=lam)
    A_exact = lam * np.eye(d)

    for _ in range(150):
        x = rng.standard_normal(d)
        bandit.update(0, x, 1.0)
        A_exact += np.outer(x, x)

    assert np.allclose(bandit.A_inv, np.linalg.inv(A_exact), atol=1e-6)


def test_ope_unbiasedness_and_dr_variance_reduction() -> None:
    env = SearchRankingEnv(n_arms=8, n_features=12, seed=7)
    bandit = SharedLinUCB(n_features=12, alpha=0.8)

    for _ in range(2000):
        X = env.sample_contexts()
        arm, _ = bandit.select_action(X)
        reward, _ = env.step(X, arm)
        bandit.update(arm, X[arm], reward)

    dataset = env.collect_logged_data(n_samples=25_000, epsilon=0.3)
    target_probs = np.array([bandit.action_probabilities(X) for X in dataset.contexts])
    true_val = float(
        np.mean([np.sum(target_probs[t] * env.expected_rewards(dataset.contexts[t])) for t in range(len(dataset))])
    )

    ips_est, ips_se = estimate_ips(dataset, target_probs, clip_max=None)
    r_hat = fit_reward_model(dataset)
    dr_est, dr_se = estimate_doubly_robust(dataset, target_probs, r_hat, clip_max=None)

    assert abs(ips_est - true_val) < 3.0 * ips_se
    assert abs(dr_est - true_val) < 3.0 * dr_se
    assert dr_se < ips_se
