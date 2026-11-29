from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.special import expit


@dataclass
class LoggedBanditDataset:
    """Historical bandit feedback logged under a stochastic policy pi_0."""
    contexts: np.ndarray        # shape (N, K, d)
    actions: np.ndarray         # shape (N,)
    rewards: np.ndarray         # shape (N,)
    propensities: np.ndarray    # shape (N,)

    def __post_init__(self) -> None:
        n = len(self.actions)
        if self.contexts.ndim != 3 or self.contexts.shape != n:
            raise ValueError(f"Expected contexts shape ({n}, K, d), got {self.contexts.shape}")
        if self.rewards.shape != (n,) or self.propensities.shape != (n,):
            raise ValueError("Rewards and propensities must have shape (N,)")
        if np.any((self.propensities <= 0.0) | (self.propensities > 1.0)):
            raise ValueError("Propensities must be strictly in (0, 1]")

    def __len__(self) -> int:
        return len(self.actions)


class SearchRankingEnv:
    """
    Simulated online search ranking environment with:
      - Joint (query, document) feature vectors x_{t,a} in R^d
      - Logistic click probability p(click | x) = sigmoid(x^T theta*)
      - Cold-start documents injected periodically with zero prior click history
    """

    def __init__(self, n_arms: int = 10, n_features: int = 16, seed: int = 42) -> None:
        if n_features < 4:
            raise ValueError("n_features must be at least 4")
        self.n_arms = n_arms
        self.d = n_features
        self.rng = np.random.default_rng(seed)

        raw_theta = self.rng.standard_normal(self.d)
        raw_theta[-1] = abs(raw_theta[-1]) + 0.8
        self.theta_true = 2.5 * (raw_theta / np.linalg.norm(raw_theta))

    def sample_contexts(self) -> np.ndarray:
        """Generate candidate feature matrix X_t of shape (n_arms, d)."""
        X = self.rng.normal(0.0, 0.7, size=(self.n_arms, self.d))
        cold_idx = int(self.rng.integers(0, self.n_arms))
        X[cold_idx, -2] = 0.0   # no historical clicks 
        X[cold_idx, -1] = 1.5   # high latent quality
        return X

    def expected_rewards(self, contexts: np.ndarray) -> np.ndarray:
        """Compute true click probabilities p_{t,a} = sigmoid(X_t @ theta_true)."""
        return expit(contexts @ self.theta_true)

    def step(self, contexts: np.ndarray, action: int) -> tuple[float, float]:
        """Execute action, sample binary click reward, and compute instantaneous regret."""
        probs = self.expected_rewards(contexts)
        reward = float(self.rng.random() < probs[action])
        regret = float(np.max(probs) - probs[action])
        return reward, regret

    def collect_logged_data(self, n_samples: int, epsilon: float = 0.25) -> LoggedBanditDataset:
        """
        Collect off-policy bandit logs using an epsilon-greedy logging policy pi_0
        that ranks greedily by feature 0 (BM25 baseline) with probability (1 - epsilon)
        and explores uniformly at random with probability epsilon.
        """
        contexts_all = np.zeros((n_samples, self.n_arms, self.d), dtype=float)
        actions_all = np.zeros(n_samples, dtype=int)
        rewards_all = np.zeros(n_samples, dtype=float)
        propensities_all = np.zeros(n_samples, dtype=float)

        for t in range(n_samples):
            X = self.sample_contexts()
            greedy_arm = int(np.argmax(X[:, 0]))

            if self.rng.random() < epsilon:
                arm = int(self.rng.integers(0, self.n_arms))
            else:
                arm = greedy_arm

            if arm == greedy_arm:
                propensity = (1.0 - epsilon) + (epsilon / self.n_arms)
            else:
                propensity = epsilon / self.n_arms

            reward, _ = self.step(X, arm)

            contexts_all[t] = X
            actions_all[t] = arm
            rewards_all[t] = reward
            propensities_all[t] = propensity

        return LoggedBanditDataset(
            contexts=contexts_all,
            actions=actions_all,
            rewards=rewards_all,
            propensities=propensities_all,
        )
