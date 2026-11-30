from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge

from src.environment import LoggedBanditDataset


def estimate_ips(dataset: LoggedBanditDataset, target_probs: np.ndarray, clip_max: float | None = 20.0,) -> tuple[float, float]:
    """IPS"""
    n = len(dataset)
    idx = np.arange(n)
    weights = target_probs[idx, dataset.actions] / dataset.propensities
    if clip_max is not None:
        weights = np.minimum(weights, clip_max)

    weighted_r = weights * dataset.rewards
    est = float(np.mean(weighted_r))
    se = float(np.std(weighted_r, ddof=1) / np.sqrt(n))
    return est, se


def estimate_snips(dataset: LoggedBanditDataset, target_probs: np.ndarray) -> float:
    """SNIPS"""
    n = len(dataset)
    idx = np.arange(n)
    weights = target_probs[idx, dataset.actions] / dataset.propensities
    denom = float(np.sum(weights))
    if denom <= 0.0:
        return 0.0
    return float(np.sum(weights * dataset.rewards) / denom)


def fit_reward_model(dataset: LoggedBanditDataset, alpha: float = 1.0) -> np.ndarray:
    n, k, d = dataset.contexts.shape
    x_taken = dataset.contexts[np.arange(n), dataset.actions]
    r_hat = np.zeros((n, k), dtype=float)
    mid = n // 2

    model_a = Ridge(alpha=alpha)
    model_a.fit(x_taken[:mid], dataset.rewards[:mid])
    r_hat[mid:] = model_a.predict(dataset.contexts[mid:].reshape(-1, d)).reshape(-1, k)

    model_b = Ridge(alpha=alpha)
    model_b.fit(x_taken[mid:], dataset.rewards[mid:])
    r_hat[:mid] = model_b.predict(dataset.contexts[:mid].reshape(-1, d)).reshape(-1, k)

    return np.clip(r_hat, 0.0, 1.0)


def estimate_doubly_robust(
    dataset: LoggedBanditDataset,
    target_probs: np.ndarray,
    reward_preds: np.ndarray,
    clip_max: float | None = 20.0,
) -> tuple[float, float]:
    """DR"""
    n = len(dataset)
    idx = np.arange(n)

    dm_term = np.sum(target_probs * reward_preds, axis=1)
    weights = target_probs[idx, dataset.actions] / dataset.propensities
    if clip_max is not None:
        weights = np.minimum(weights, clip_max)

    residual = dataset.rewards - reward_preds[idx, dataset.actions]
    dr_values = dm_term + weights * residual

    est = float(np.mean(dr_values))
    se = float(np.std(dr_values, ddof=1) / np.sqrt(n))
    return est, se
