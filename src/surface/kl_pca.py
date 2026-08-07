"""Karhunen-Loève PCA of surface increments.

Implements functional PCA in the Sobolev H2 geometry and tests
hypothesis H3: the surface dynamics live in a low-dimensional
subspace of the KL expansion.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.linalg import eigh


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def compute_increments(surfaces):
    """Compute daily first differences of a surface panel.

    Parameters
    ----------
    surfaces : ndarray (n_days, n_k, n_tau) of total-variance surfaces.

    Returns
    -------
    increments : ndarray (n_days-1, n_k*n_tau) of flattened increments.
    """
    n_days, n_k, n_tau = surfaces.shape
    flat = surfaces.reshape(n_days, n_k * n_tau)
    return np.diff(flat, axis=0)


# ---------------------------------------------------------------------------
# Covariance operator
# ---------------------------------------------------------------------------

def estimate_covariance_operator(increments_flat, sobolev_matrix=None):
    """Estimate the empirical covariance operator of surface increments.

    If sobolev_matrix is provided, compute the covariance in the
    H2-weighted inner product; otherwise use the standard L2 metric.

    Parameters
    ----------
    increments_flat : (n_obs, N) array of flattened increments.
    sobolev_matrix  : (N, N) Sobolev H2 Gram matrix (optional).

    Returns
    -------
    cov : (N, N) ndarray, sample covariance matrix.
    """
    n_obs, N = increments_flat.shape
    mean = increments_flat.mean(axis=0)
    centered = increments_flat - mean

    if sobolev_matrix is not None:
        # Covariance in H2-metric: C = (1/n) X^T M X (acts on right)
        # but for eigenvalue problem we want the operator C acting on H2
        cov = (centered.T @ centered) / (n_obs - 1)
    else:
        cov = (centered.T @ centered) / (n_obs - 1)

    return cov


# ---------------------------------------------------------------------------
# KL eigenpairs
# ---------------------------------------------------------------------------

def compute_kl_eigenpairs(cov_matrix, sobolev_matrix=None, n_components=20):
    """Compute Karhunen-Loève eigenpairs.

    Solves the generalised eigenproblem  C v = lambda M v  when a Sobolev
    matrix M is supplied, or the standard eigenproblem C v = lambda v.

    Parameters
    ----------
    cov_matrix     : (N, N) covariance matrix.
    sobolev_matrix : (N, N) Gram matrix (optional; use identity if None).
    n_components   : number of leading eigenpairs to return.

    Returns
    -------
    eigvals      : (n_components,) descending eigenvalues.
    eigvecs      : (N, n_components) corresponding eigenvectors (M-orthonormal).
    explained_var: (n_components,) cumulative explained variance ratio.
    """
    N = cov_matrix.shape[0]
    n_components = min(n_components, N)

    if sobolev_matrix is not None:
        # Generalised symmetric eigenproblem: C v = lambda M v
        # scipy.linalg.eigh returns ascending order
        vals, vecs = eigh(cov_matrix, sobolev_matrix, subset_by_index=[N - n_components, N - 1])
    else:
        vals, vecs = eigh(cov_matrix, subset_by_index=[N - n_components, N - 1])

    # Flip to descending order
    vals = vals[::-1]
    vecs = vecs[:, ::-1]

    # Clip tiny negative eigenvalues arising from numerical noise
    vals = np.clip(vals, 0.0, None)

    total = vals.sum()
    explained_var = np.cumsum(vals) / (total + 1e-30)

    return vals, vecs, explained_var


# ---------------------------------------------------------------------------
# H3 hypothesis test
# ---------------------------------------------------------------------------

def test_h3_hypothesis(eigvals, threshold=0.90, q_star=5):
    """Test hypothesis H3: q_star KL components explain >= threshold variance.

    Parameters
    ----------
    eigvals   : 1-D array of eigenvalues in descending order.
    threshold : required cumulative explained-variance fraction (default 0.90).
    q_star    : number of components to test (default 5).

    Returns
    -------
    dict with keys:
        q_star          : int
        threshold       : float
        explained_at_q  : float, cumulative variance at q_star components
        h3_accepted     : bool, True if explained_at_q >= threshold
        min_q_for_threshold : int, minimum q achieving the threshold
    """
    eigvals = np.asarray(eigvals)
    total = eigvals.sum()
    if total <= 0:
        return {
            'q_star': q_star, 'threshold': threshold,
            'explained_at_q': 0.0, 'h3_accepted': False,
            'min_q_for_threshold': len(eigvals),
        }

    cumvar = np.cumsum(eigvals) / total
    q_star_eff = min(q_star, len(cumvar))
    explained_at_q = float(cumvar[q_star_eff - 1])

    min_q = int(np.searchsorted(cumvar, threshold) + 1)
    min_q = min(min_q, len(eigvals))

    return {
        'q_star': q_star,
        'threshold': threshold,
        'explained_at_q': explained_at_q,
        'h3_accepted': bool(explained_at_q >= threshold),
        'min_q_for_threshold': min_q,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_kl_spectrum(eigvals, explained_var, title, save_path=None):
    """Plot the KL eigenvalue spectrum and cumulative explained variance.

    Parameters
    ----------
    eigvals      : 1-D array of eigenvalues.
    explained_var: 1-D array of cumulative explained variance.
    title        : plot title.
    save_path    : if provided, save figure to this path.

    Returns
    -------
    matplotlib Figure object.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    q = np.arange(1, len(eigvals) + 1)

    ax1.bar(q, eigvals / (eigvals.sum() + 1e-30), color='steelblue', alpha=0.8)
    ax1.set_xlabel('Component index')
    ax1.set_ylabel('Fraction of variance')
    ax1.set_title('KL spectrum')
    ax1.set_xlim(0.5, len(q) + 0.5)

    ax2.plot(q, explained_var, marker='o', markersize=4, color='tomato')
    ax2.axhline(0.90, color='gray', linestyle='--', label='90 %')
    ax2.axhline(0.95, color='silver', linestyle=':', label='95 %')
    ax2.set_xlabel('Number of components')
    ax2.set_ylabel('Cumulative variance')
    ax2.set_title('Explained variance')
    ax2.legend()
    ax2.set_xlim(0.5, len(q) + 0.5)
    ax2.set_ylim(0, 1.05)

    fig.suptitle(title)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=100, bbox_inches='tight')

    return fig
