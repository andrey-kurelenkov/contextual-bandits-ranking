from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np
from scipy.special import softmax


class ContextualBandit(ABC):
    """Base interface for contextual multi-armed bandits in search ranking."""

    @abstractmethod
    def select_action(self, contexts: np.ndarray) -> tuple[int, np.ndarray]:
        """contexts: (K, d) -> returns (chosen_arm, scores of shape (K,))"""

    @abstractmethod
    def update(self, arm: int, context: np.ndarray, reward: float) -> None:
        """context: (d,)"""

    def action_probabilities(self, contexts: np.ndarray, temperature: float = 0.05) -> np.ndarray:
        """Convert scores to stochastic policy pi(a | x) via softmax for OPE."""
        _, scores = self.select_action(contexts)
        return softmax(scores / temperature)


class SharedLinUCB(ContextualBandit):

    def __init__(self, n_features: int, alpha: float = 1.0, l2_reg: float = 1.0) -> None:
        self.d = n_features
        self.alpha = alpha
        self.A_inv = (1.0 / l2_reg) * np.eye(self.d)
        self.b = np.zeros(self.d)

    def select_action(self, contexts: np.ndarray) -> tuple[int, np.ndarray]:
        theta_hat = self.A_inv @ self.b
        mean_reward = contexts @ theta_hat

        proj = contexts @ self.A_inv
        quad_form = np.sum(proj * contexts, axis=1)
        ucb_bonus = self.alpha * np.sqrt(np.maximum(quad_form, 0.0))

        scores = mean_reward + ucb_bonus
        return int(np.argmax(scores)), scores

    def update(self, arm: int, context: np.ndarray, reward: float) -> None:
        x = context.reshape(-1)
        u = self.A_inv @ x
        denom = 1.0 + float(x @ u)
        self.A_inv -= np.outer(u, u) / denom
        self.b += reward * x


class DisjointLinUCB(ContextualBandit):
    """LinUCB with O(d^2) Sherman-Morrison updates."""

    def __init__(self, n_arms: int, n_features: int, alpha: float = 1.0, l2_reg: float = 1.0) -> None:
        self.n_arms = n_arms
        self.d = n_features
        self.alpha = alpha
        self.A_inv = np.array([(1.0 / l2_reg) * np.eye(self.d) for _ in range(n_arms)])
        self.b = np.zeros((n_arms, self.d))

    def select_action(self, contexts: np.ndarray) -> tuple[int, np.ndarray]:
        theta_hat = np.einsum("aij,aj->ai", self.A_inv, self.b)
        mean_reward = np.einsum("ai,ai->a", contexts, theta_hat)
        quad_form = np.einsum("ai,aij,aj->a", contexts, self.A_inv, contexts)
        ucb_bonus = self.alpha * np.sqrt(np.maximum(quad_form, 0.0))

        scores = mean_reward + ucb_bonus
        return int(np.argmax(scores)), scores

    def update(self, arm: int, context: np.ndarray, reward: float) -> None:
        x = context.reshape(-1)
        u = self.A_inv[arm] @ x
        denom = 1.0 + float(x @ u)
        self.A_inv[arm] -= np.outer(u, u) / denom
        self.b[arm] += reward * x


class BayesianLinearThompsonSampling(ContextualBandit):
    """Thompson Sampling with Gaussian conjugate posterior N(theta_hat, v^2 A^{-1})."""

    def __init__(self, n_features: int, v: float = 0.25, l2_reg: float = 1.0, seed: int = 42) -> None:
        self.d = n_features
        self.v = v
        self.A_inv = (1.0 / l2_reg) * np.eye(self.d)
        self.b = np.zeros(self.d)
        self.rng = np.random.default_rng(seed)

    def select_action(self, contexts: np.ndarray) -> tuple[int, np.ndarray]:
        theta_hat = self.A_inv @ self.b
        cov = (self.v ** 2) * self.A_inv
        cov = 0.5 * (cov + cov.T) + 1e-9 * np.eye(self.d)
        L = np.linalg.cholesky(cov)
        theta_sample = theta_hat + L @ self.rng.standard_normal(self.d)

        scores = contexts @ theta_sample
        return int(np.argmax(scores)), scores

    def update(self, arm: int, context: np.ndarray, reward: float) -> None:
        x = context.reshape(-1)
        u = self.A_inv @ x
        denom = 1.0 + float(x @ u)
        self.A_inv -= np.outer(u, u) / denom
        self.b += reward * x


class BetaBernoulliThompsonSampling(ContextualBandit):
    """Beta-Bernoulli conjugate baseline."""

    def __init__(self, n_arms: int, seed: int = 42) -> None:
        self.alphas = np.ones(n_arms, dtype=float)
        self.betas = np.ones(n_arms, dtype=float)
        self.rng = np.random.default_rng(seed)

    def select_action(self, contexts: np.ndarray) -> tuple[int, np.ndarray]:
        scores = self.rng.beta(self.alphas, self.betas)
        return int(np.argmax(scores)), scores

    def update(self, arm: int, context: np.ndarray, reward: float) -> None:
        r = float(np.clip(reward, 0.0, 1.0))
        self.alphas[arm] += r
        self.betas[arm] += 1.0 - r
