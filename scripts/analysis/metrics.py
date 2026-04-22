"""Attribution stability metrics for OOD x SHAP audit.

Implements the 5 metrics defined in architecture section 4.5:
    Y1 Feature Agreement (FA)
    Y2 Rank Agreement (RA)
    Y3 Spearman Rank Correlation (SRC)
    Y4 Attribution Magnitude L2 Shift
    Y5 Sign Agreement (SA)

Based on Krishna et al. (2022) disagreement framework, extended to
clean-versus-corrupted comparison.

All functions take two attribution vectors (clean and corrupted) and return
a scalar stability score in [0, 1] for FA/RA/SRC/SA or a non-negative scalar
for L2 shift (where smaller is more stable).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.stats import spearmanr


def _flatten_top_k_indices(attribution: np.ndarray, k: int) -> np.ndarray:
    """Return indices of the top-k features by absolute attribution."""
    flat = np.abs(attribution).ravel()
    if k >= flat.size:
        return np.argsort(-flat)
    return np.argpartition(-flat, k)[:k]


def feature_agreement(
    attr_clean: np.ndarray,
    attr_ood: np.ndarray,
    k: int = 100,
) -> float:
    """Y1: Fraction of top-k features shared between clean and OOD attributions.

    Range: [0, 1], higher = more stable.
    """
    top_clean = set(_flatten_top_k_indices(attr_clean, k).tolist())
    top_ood = set(_flatten_top_k_indices(attr_ood, k).tolist())
    return len(top_clean & top_ood) / k


def rank_agreement(
    attr_clean: np.ndarray,
    attr_ood: np.ndarray,
    k: int = 100,
) -> float:
    """Y2: Fraction of top-k features at identical rank positions.

    Stricter than feature_agreement: requires the same position, not just
    membership in the top-k.
    """
    clean_flat = np.abs(attr_clean).ravel()
    ood_flat = np.abs(attr_ood).ravel()

    # Get sorted indices (descending)
    clean_order = np.argsort(-clean_flat)[:k]
    ood_order = np.argsort(-ood_flat)[:k]

    # Count positions where the feature index matches
    matches = int((clean_order == ood_order).sum())
    return matches / k


def spearman_rank_correlation(
    attr_clean: np.ndarray,
    attr_ood: np.ndarray,
) -> float:
    """Y3: Spearman rank correlation over the full attribution vector.

    Range: [-1, 1], 1 = perfect monotonic agreement.
    """
    clean_flat = np.abs(attr_clean).ravel()
    ood_flat = np.abs(attr_ood).ravel()
    rho, _ = spearmanr(clean_flat, ood_flat)
    return float(rho) if not np.isnan(rho) else 0.0


def l2_magnitude_shift(
    attr_clean: np.ndarray,
    attr_ood: np.ndarray,
) -> float:
    """Y4: Normalized L2 distance between clean and OOD attribution vectors.

    Formula: ||A_clean - A_ood||_2 / ||A_clean||_2
    Range: [0, inf), smaller = more stable, 0 = identical.
    """
    clean_flat = attr_clean.ravel().astype(np.float64)
    ood_flat = attr_ood.ravel().astype(np.float64)
    numerator = float(np.linalg.norm(clean_flat - ood_flat))
    denominator = float(np.linalg.norm(clean_flat))
    if denominator < 1e-12:
        return 0.0
    return numerator / denominator


def sign_agreement(
    attr_clean: np.ndarray,
    attr_ood: np.ndarray,
    k: int = 100,
) -> float:
    """Y5: Fraction of top-k features with matching sign (+/-).

    Considers only features in the intersection of top-k of both.
    Range: [0, 1], 1 = all shared features have matching direction.
    """
    top_clean = set(_flatten_top_k_indices(attr_clean, k).tolist())
    top_ood = set(_flatten_top_k_indices(attr_ood, k).tolist())
    shared = top_clean & top_ood

    if not shared:
        return 0.0

    clean_flat = attr_clean.ravel()
    ood_flat = attr_ood.ravel()

    matching = 0
    for idx in shared:
        if np.sign(clean_flat[idx]) == np.sign(ood_flat[idx]):
            matching += 1
    return matching / len(shared)


def all_metrics(
    attr_clean: np.ndarray,
    attr_ood: np.ndarray,
    k: int = 100,
) -> dict:
    """Compute all five stability metrics at once."""
    return {
        "feature_agreement": feature_agreement(attr_clean, attr_ood, k),
        "rank_agreement": rank_agreement(attr_clean, attr_ood, k),
        "spearman_rank_correlation": spearman_rank_correlation(attr_clean, attr_ood),
        "l2_magnitude_shift": l2_magnitude_shift(attr_clean, attr_ood),
        "sign_agreement": sign_agreement(attr_clean, attr_ood, k),
    }


# -----------------------------------------------------------------------------
# Self-test
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # Test 1: Identical vectors -> all metrics should be perfect
    a = rng.standard_normal(1000)
    metrics = all_metrics(a, a)
    print("Test 1 (identical):", metrics)
    assert metrics["feature_agreement"] == 1.0
    assert metrics["rank_agreement"] == 1.0
    assert abs(metrics["spearman_rank_correlation"] - 1.0) < 1e-6
    assert metrics["l2_magnitude_shift"] == 0.0
    assert metrics["sign_agreement"] == 1.0

    # Test 2: Completely random -> metrics should be near chance
    b = rng.standard_normal(1000)
    metrics = all_metrics(a, b)
    print("Test 2 (random):", metrics)

    # Test 3: Sign flip -> FA and RA can be high, SA should be 0
    c = -a
    metrics = all_metrics(a, c)
    print("Test 3 (sign flip):", metrics)
    assert metrics["sign_agreement"] == 0.0

    print("\nAll self-tests passed.")
