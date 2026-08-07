"""Karhunen-Loève truncation diagnostics.

Implements covariance operator simulation, KL expansion, truncation-error
analysis, and spectrum plotting for the total variance process.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing import Any


# ---------------------------------------------------------------------------
# Covariance operator
# ---------------------------------------------------------------------------

def define_covariance_operator(
    n_modes: int = 20,
    decay_rate: float = 0.5,
    seed: int = 42,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Define a synthetic covariance operator via exponential eigenvalue decay.

    Constructs eigenvalues λ_j = exp(−decay_rate · j) and a random orthonormal
    eigenvector matrix (obtained by QR decomposition of a random Gaussian
    matrix).

    Parameters
    ----------
    n_modes:
        Number of KL modes (dimension of the operator).
    decay_rate:
        Exponential decay rate for eigenvalues.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    tuple
        (eigvals, eigvecs) where eigvals has shape (n_modes,) and eigvecs
        has shape (n_modes, n_modes) with orthonormal columns.
    """
    rng = np.random.default_rng(seed)
    j = np.arange(1, n_modes + 1, dtype=float)
    eigvals = np.exp(-decay_rate * j)

    # Random orthonormal basis via QR
    G = rng.standard_normal((n_modes, n_modes))
    eigvecs, _ = np.linalg.qr(G)
    return eigvals, eigvecs


# ---------------------------------------------------------------------------
# KL increment simulation
# ---------------------------------------------------------------------------

def simulate_kl_increments(
    eigvals: NDArray[np.float64],
    eigvecs: NDArray[np.float64],
    n_samples: int = 1000,
    seed: int = 42,
) -> NDArray[np.float64]:
    """Simulate samples from the KL expansion.

    Each sample X = Σ_j √λ_j ξ_j e_j where ξ_j ~ N(0,1) i.i.d.

    Parameters
    ----------
    eigvals:
        Eigenvalues λ_j, shape (n_modes,).
    eigvecs:
        Eigenvectors e_j as columns, shape (n_modes, n_modes).
    n_samples:
        Number of sample paths to generate.
    seed:
        Random seed.

    Returns
    -------
    ndarray
        Samples array of shape (n_samples, n_modes).
    """
    rng = np.random.default_rng(seed)
    n_modes = len(eigvals)
    xi = rng.standard_normal((n_samples, n_modes))
    # Scale each mode by sqrt(lambda_j)
    scaled_xi = xi * np.sqrt(eigvals)[np.newaxis, :]
    # Project onto eigenvectors: samples in the original space
    return scaled_xi @ eigvecs.T


# ---------------------------------------------------------------------------
# KL truncation error
# ---------------------------------------------------------------------------

def kl_truncation_error(
    eigvals: NDArray[np.float64],
    eigvecs: NDArray[np.float64],
    n_samples: int = 1000,
    q: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    """Compute empirical and theoretical KL q-term truncation errors.

    The theoretical mean-square truncation error for retaining q modes is:
        E[‖X − X_q‖²] = Σ_{j=q+1}^{n} λ_j

    The empirical error is computed from Monte-Carlo samples.

    Parameters
    ----------
    eigvals:
        Eigenvalues λ_j, shape (n_modes,).
    eigvecs:
        Eigenvectors, shape (n_modes, n_modes).
    n_samples:
        Monte-Carlo sample count.
    q:
        Number of KL modes retained.
    seed:
        Random seed.

    Returns
    -------
    dict with keys:
        empirical_error     : empirical mean-square truncation error
        theoretical_error   : theoretical sum of truncated eigenvalues
        relative_difference : |empirical - theoretical| / theoretical
    """
    rng = np.random.default_rng(seed)
    n_modes = len(eigvals)
    xi = rng.standard_normal((n_samples, n_modes))

    # Full reconstruction
    full_samples = (xi * np.sqrt(eigvals)[np.newaxis, :]) @ eigvecs.T

    # q-term truncated reconstruction
    trunc_samples = (xi[:, :q] * np.sqrt(eigvals[:q])[np.newaxis, :]) @ eigvecs[:, :q].T

    # Empirical mean-square error
    diff = full_samples - trunc_samples
    empirical_error = float(np.mean(np.sum(diff ** 2, axis=1)))

    # Theoretical error: sum of discarded eigenvalues
    theoretical_error = float(np.sum(eigvals[q:]))

    relative_difference = (
        abs(empirical_error - theoretical_error) / max(theoretical_error, 1e-15)
    )

    return {
        "empirical_error": empirical_error,
        "theoretical_error": theoretical_error,
        "relative_difference": relative_difference,
    }


# ---------------------------------------------------------------------------
# KL diagnostics runner
# ---------------------------------------------------------------------------

def run_kl_diagnostics(
    n_grid: int = 100,
    n_modes: int = 20,
    q_vals: list[int] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run a full suite of KL diagnostics.

    Parameters
    ----------
    n_grid:
        Spatial grid size (used as n_modes here for the covariance operator).
    n_modes:
        Number of KL modes in the operator.
    q_vals:
        List of truncation levels to test. Defaults to [1, 2, 5, 10].
    seed:
        Random seed.

    Returns
    -------
    dict with keys:
        eigvals            : ndarray of eigenvalues
        eigvecs            : ndarray of eigenvectors
        explained_variance : ndarray, cumulative explained variance
        truncation_results : dict mapping q -> truncation error dict
        samples            : ndarray of simulated samples
    """
    if q_vals is None:
        q_vals = [1, 2, 5, 10]

    eigvals, eigvecs = define_covariance_operator(
        n_modes=n_modes, decay_rate=0.5, seed=seed
    )

    explained_variance = np.cumsum(eigvals) / np.sum(eigvals)

    samples = simulate_kl_increments(eigvals, eigvecs, n_samples=500, seed=seed)

    truncation_results: dict[int, dict[str, float]] = {}
    for q in q_vals:
        if q < n_modes:
            truncation_results[q] = kl_truncation_error(
                eigvals, eigvecs, n_samples=500, q=q, seed=seed
            )

    return {
        "eigvals": eigvals,
        "eigvecs": eigvecs,
        "explained_variance": explained_variance,
        "truncation_results": truncation_results,
        "samples": samples,
    }


# ---------------------------------------------------------------------------
# KL spectrum plot
# ---------------------------------------------------------------------------

def plot_kl_spectrum(
    eigvals: NDArray[np.float64],
    explained_variance: NDArray[np.float64],
    save_path: str | None = None,
) -> None:
    """Plot the KL eigenvalue spectrum and cumulative explained variance.

    Parameters
    ----------
    eigvals:
        Eigenvalues in decreasing order.
    explained_variance:
        Cumulative explained variance fraction, shape (n_modes,).
    save_path:
        If provided, save the figure to this file path; otherwise display.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].semilogy(np.arange(1, len(eigvals) + 1), eigvals, "o-", color="steelblue")
    axes[0].set_xlabel("Mode index j")
    axes[0].set_ylabel("Eigenvalue λ_j")
    axes[0].set_title("KL Eigenvalue Spectrum")
    axes[0].grid(True, which="both", alpha=0.3)

    axes[1].plot(np.arange(1, len(eigvals) + 1), explained_variance, "s-", color="darkorange")
    axes[1].axhline(0.99, color="red", linestyle="--", label="99% threshold")
    axes[1].set_xlabel("Number of modes q")
    axes[1].set_ylabel("Cumulative explained variance")
    axes[1].set_title("KL Cumulative Explained Variance")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    else:
        plt.show()
    plt.close(fig)
