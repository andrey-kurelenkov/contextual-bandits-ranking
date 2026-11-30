from __future__ import annotations

import time
import numpy as np

from src.bandits import (
    BayesianLinearThompsonSampling,
    BetaBernoulliThompsonSampling,
    DisjointLinUCB,
    SharedLinUCB,
)
from src.environment import SearchRankingEnv
from src.ope import estimate_doubly_robust, estimate_ips, estimate_snips, fit_reward_model


def main() -> None:
    n_rounds = 8_000
    n_arms = 10
    n_features = 16

    env = SearchRankingEnv(n_arms=n_arms, n_features=n_features, seed=42)
    contexts_stream = [env.sample_contexts() for _ in range(n_rounds)]

    policies = {
        "Random Baseline": None,
        "Beta-Bernoulli TS": BetaBernoulliThompsonSampling(n_arms=n_arms, seed=42),
        "Disjoint LinUCB": DisjointLinUCB(n_arms=n_arms, n_features=n_features, alpha=0.8),
        "Shared LinUCB (O(d^2))": SharedLinUCB(n_features=n_features, alpha=0.8),
        "Linear Thompson Sampling": BayesianLinearThompsonSampling(n_features=n_features, v=0.25, seed=42),
    }

    rng = np.random.default_rng(123)
    print(f"=== Online Ranking Benchmark (T={n_rounds}, K={n_arms}, d={n_features}) ===")
    print(f"{'Policy':<28} | {'Cum. Regret':>12} | {'Avg CTR':>8} | {'Step (ms)':>10}")

    trained_shared_linucb = policies["Shared LinUCB (O(d^2))"]

    for name, policy in policies.items():
        # Reset environment RNG per policy for fair stochastic reward draws
        eval_env = SearchRankingEnv(n_arms=n_arms, n_features=n_features, seed=42)
        cum_regret = 0.0
        total_clicks = 0.0

        t0 = time.perf_counter()
        for X in contexts_stream:
            if policy is None:
                arm = int(rng.integers(0, n_arms))
            else:
                arm, _ = policy.select_action(X)

            reward, regret = eval_env.step(X, arm)
            cum_regret += regret
            total_clicks += reward

            if policy is not None:
                policy.update(arm, X[arm], reward)

        elapsed_ms = ((time.perf_counter() - t0) / n_rounds) * 1000.0
        avg_ctr = total_clicks / n_rounds
        print(f"{name:<28} | {cum_regret:>12.2f} | {avg_ctr:>8.4f} | {elapsed_ms:>10.4f}")

    # Off-Policy Evaluation (OPE) on logged bandit feedback
    print("\n=== Counterfactual Off-Policy Evaluation (N=15,000 logged sessions) ===")
    log_env = SearchRankingEnv(n_arms=n_arms, n_features=n_features, seed=42)
    dataset = log_env.collect_logged_data(n_samples=15_000, epsilon=0.25)

    target_probs = np.array([trained_shared_linucb.action_probabilities(X) for X in dataset.contexts])
    on_policy_gt = float(
        np.mean([np.sum(target_probs[t] * log_env.expected_rewards(dataset.contexts[t])) for t in range(len(dataset))])
    )

    ips_est, ips_se = estimate_ips(dataset, target_probs)
    snips_est = estimate_snips(dataset, target_probs)
    r_hat = fit_reward_model(dataset)
    dr_est, dr_se = estimate_doubly_robust(dataset, target_probs, r_hat)

    print(f"Logging Policy (pi_0) CTR : {dataset.rewards.mean():.4f}")
    print(f"On-Policy Ground Truth    : {on_policy_gt:.4f}")
    print(f"IPS Estimate              : {ips_est:.4f} (+/- {ips_se:.4f})")
    print(f"SNIPS Estimate            : {snips_est:.4f}")
    print(f"Doubly Robust (DR)        : {dr_est:.4f} (+/- {dr_se:.4f})")


if __name__ == "__main__":
    main()
