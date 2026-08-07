"""Grid utilities: derivative operators and Sobolev H2 inner-product matrix."""

import numpy as np
import scipy.sparse as sp

DEFAULT_K_GRID = np.linspace(-1.5, 0.5, 41)
DEFAULT_TAU_GRID = np.logspace(np.log10(7 / 365), np.log10(2.0), 21)


# ---------------------------------------------------------------------------
# Derivative operators (sparse)
# ---------------------------------------------------------------------------

def build_derivative_operators(k_grid, tau_grid):
    """Build sparse finite-difference operators acting on flattened surfaces.

    The surface is stored row-major: flat index = i * n_tau + j where i
    indexes k and j indexes tau.

    Returns
    -------
    D_k   : (n_k*n_tau, n_k*n_tau) sparse – first derivative in k
    D_kk  : (n_k*n_tau, n_k*n_tau) sparse – second derivative in k
    D_tau : (n_k*n_tau, n_k*n_tau) sparse – first derivative in tau
    """
    n_k = len(k_grid)
    n_tau = len(tau_grid)
    N = n_k * n_tau

    # --- D_k: central differences in k, one-sided at boundaries ----------
    rows_k, cols_k, vals_k = [], [], []
    rows_kk, cols_kk, vals_kk = [], [], []

    for i in range(n_k):
        for j in range(n_tau):
            idx = i * n_tau + j

            # First derivative (D_k)
            if i == 0:
                # forward difference
                h = k_grid[1] - k_grid[0]
                rows_k += [idx, idx]
                cols_k += [idx, idx + n_tau]
                vals_k += [-1.0 / h, 1.0 / h]
            elif i == n_k - 1:
                # backward difference
                h = k_grid[-1] - k_grid[-2]
                rows_k += [idx, idx]
                cols_k += [idx - n_tau, idx]
                vals_k += [-1.0 / h, 1.0 / h]
            else:
                # central difference
                h_back = k_grid[i] - k_grid[i - 1]
                h_fwd = k_grid[i + 1] - k_grid[i]
                h = h_back + h_fwd
                rows_k += [idx, idx, idx]
                cols_k += [idx - n_tau, idx, idx + n_tau]
                vals_k += [-1.0 / h, 0.0, 1.0 / h]

            # Second derivative (D_kk)
            if i == 0 or i == n_k - 1:
                # zero Neumann (or just zero) at boundaries
                pass
            else:
                h_back = k_grid[i] - k_grid[i - 1]
                h_fwd = k_grid[i + 1] - k_grid[i]
                h2 = 0.5 * (h_back + h_fwd)
                rows_kk += [idx, idx, idx]
                cols_kk += [idx - n_tau, idx, idx + n_tau]
                vals_kk += [1.0 / (h_back * h2), -1.0 / (h_back * h2) - 1.0 / (h_fwd * h2),
                             1.0 / (h_fwd * h2)]

    D_k = sp.csr_matrix((vals_k, (rows_k, cols_k)), shape=(N, N))
    D_kk = sp.csr_matrix((vals_kk, (rows_kk, cols_kk)), shape=(N, N))

    # --- D_tau: central differences in tau, one-sided at boundaries -------
    rows_t, cols_t, vals_t = [], [], []

    for i in range(n_k):
        for j in range(n_tau):
            idx = i * n_tau + j

            if j == 0:
                h = tau_grid[1] - tau_grid[0]
                rows_t += [idx, idx]
                cols_t += [idx, idx + 1]
                vals_t += [-1.0 / h, 1.0 / h]
            elif j == n_tau - 1:
                h = tau_grid[-1] - tau_grid[-2]
                rows_t += [idx, idx]
                cols_t += [idx - 1, idx]
                vals_t += [-1.0 / h, 1.0 / h]
            else:
                h_back = tau_grid[j] - tau_grid[j - 1]
                h_fwd = tau_grid[j + 1] - tau_grid[j]
                h = h_back + h_fwd
                rows_t += [idx, idx, idx]
                cols_t += [idx - 1, idx, idx + 1]
                vals_t += [-1.0 / h, 0.0, 1.0 / h]

    D_tau = sp.csr_matrix((vals_t, (rows_t, cols_t)), shape=(N, N))

    return D_k, D_kk, D_tau


# ---------------------------------------------------------------------------
# Sobolev H2 inner product
# ---------------------------------------------------------------------------

def sobolev_h2_matrix(k_grid, tau_grid):
    """Build the Sobolev H2 Gram matrix M on the product grid.

    M = I + D_k^T D_k + D_kk^T D_kk + D_tau^T D_tau

    Returns a dense (N, N) ndarray where N = n_k * n_tau.
    """
    D_k, D_kk, D_tau = build_derivative_operators(k_grid, tau_grid)
    N = len(k_grid) * len(tau_grid)
    M = (
        sp.eye(N, format='csr')
        + D_k.T @ D_k
        + D_kk.T @ D_kk
        + D_tau.T @ D_tau
    )
    return M.toarray()


def sobolev_h2_inner_product(u_flat, v_flat, k_grid, tau_grid, M):
    """Compute <u, v>_{H2} = u^T M v using precomputed matrix M.

    Parameters
    ----------
    u_flat, v_flat : 1-D arrays of length n_k * n_tau.
    k_grid, tau_grid : grids (not used when M is provided, kept for API).
    M              : precomputed Sobolev matrix from sobolev_h2_matrix.

    Returns
    -------
    float
    """
    return float(u_flat @ M @ v_flat)
