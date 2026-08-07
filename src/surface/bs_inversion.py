"""Black-Scholes inversion utilities: price <-> total variance."""

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq


# ---------------------------------------------------------------------------
# Black-Scholes call price in (k, w) parametrisation
# ---------------------------------------------------------------------------

def bs_call_price(k, w):
    """Undiscounted BS call price as function of log-moneyness k and total var w.

    C(k, w) = N(d+) - exp(k) * N(d-)
    where  d+ = -k/sqrt(w) + sqrt(w)/2
           d- = d+ - sqrt(w)

    Parameters
    ----------
    k : float or ndarray, log-moneyness = log(K/F).
    w : float or ndarray, total variance = sigma^2 * tau  (w > 0).

    Returns
    -------
    Undiscounted call price relative to forward (i.e., call / F).
    """
    w = np.asarray(w, dtype=float)
    k = np.asarray(k, dtype=float)
    sqrtw = np.sqrt(np.clip(w, 1e-12, None))
    d_plus = -k / sqrtw + sqrtw / 2.0
    d_minus = d_plus - sqrtw
    return norm.cdf(d_plus) - np.exp(k) * norm.cdf(d_minus)


# ---------------------------------------------------------------------------
# Inversion: call price -> total variance
# ---------------------------------------------------------------------------

def bs_call_to_total_var(k, c, tol=1e-8):
    """Invert bs_call_price via Brent's method.

    Parameters
    ----------
    k   : float, log-moneyness.
    c   : float, observed undiscounted call price (must be > intrinsic).
    tol : float, convergence tolerance.

    Returns
    -------
    w : float, total variance.
    """
    intrinsic = max(1.0 - np.exp(k), 0.0)
    if c <= intrinsic + 1e-12:
        # Below intrinsic – clamp to a tiny value
        c = intrinsic + 1e-10

    def objective(w):
        return bs_call_price(k, w) - c

    # Find a bracket
    w_lo, w_hi = 1e-8, 20.0
    try:
        w = brentq(objective, w_lo, w_hi, xtol=tol, full_output=False)
    except ValueError:
        # Fallback: return midpoint of a plausible range
        w = 0.04
    return w


def surface_price_to_var(c_grid, k_grid):
    """Convert a grid of call prices to total variance.

    Parameters
    ----------
    c_grid : ndarray shape (n_k, n_tau).
    k_grid : 1-D array length n_k.

    Returns
    -------
    w_grid : ndarray same shape as c_grid.
    """
    n_k, n_tau = c_grid.shape
    w_grid = np.empty_like(c_grid)
    for i in range(n_k):
        for j in range(n_tau):
            w_grid[i, j] = bs_call_to_total_var(k_grid[i], c_grid[i, j])
    return w_grid


def surface_var_to_price(w_grid, k_grid):
    """Convert a grid of total-variance values to call prices.

    Parameters
    ----------
    w_grid : ndarray shape (n_k, n_tau).
    k_grid : 1-D array length n_k.

    Returns
    -------
    c_grid : ndarray same shape.
    """
    n_k, n_tau = w_grid.shape
    c_grid = np.empty_like(w_grid)
    for i in range(n_k):
        c_grid[i, :] = bs_call_price(k_grid[i], w_grid[i, :])
    return c_grid


def roundtrip_check(w_grid, k_grid, tol=1e-6, tv_floor=1e-6):
    """Verify that w -> price -> w round-trips within tolerance.

    Only cells with sufficient time value are checked.  Both deep OTM calls
    (near-zero price) and deep ITM calls (price ≈ intrinsic) have near-zero
    time value and are ill-conditioned for inversion.

    Parameters
    ----------
    w_grid   : ndarray (n_k, n_tau).
    k_grid   : 1-D array.
    tol      : absolute tolerance on |w_rec - w|.
    tv_floor : minimum time value = c - intrinsic to include in the check.

    Returns
    -------
    bool – True if max absolute error over valid cells < tol (or no valid cells).
    """
    c_grid = surface_var_to_price(w_grid, k_grid)
    intrinsics = np.array([max(1.0 - np.exp(k), 0.0) for k in k_grid])
    time_value = c_grid - intrinsics[:, np.newaxis]
    valid = time_value > tv_floor
    if not valid.any():
        return True
    w_rec = surface_price_to_var(c_grid, k_grid)
    return bool(np.max(np.abs((w_rec - w_grid)[valid])) < tol)
