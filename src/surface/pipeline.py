"""Surface-construction pipelines.

Pipeline A – Fengler (2009): RBF interpolation with monotonicity post-processing.
Pipeline B – Cohen et al.:   Convex projection onto the arbitrage-free cone.
"""

import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator

from src.surface.bs_inversion import surface_var_to_price, surface_price_to_var
from data.synthetic_surfaces import add_noise_quotes


# ---------------------------------------------------------------------------
# Helper: DataFrame <-> grid conversion
# ---------------------------------------------------------------------------

def _df_to_scattered(df):
    """Return (points, values) arrays from a DataFrame with cols [k, tau, c]."""
    pts = df[['k', 'tau']].to_numpy(dtype=float)
    vals = df['c'].to_numpy(dtype=float)
    return pts, vals


def _synthetic_surface_to_df(w_surface, k_grid, tau_grid, noise_seed=None):
    """Convert a (n_k, n_tau) total-variance surface to a scattered-quotes DataFrame."""
    c_grid = surface_var_to_price(w_surface, k_grid)
    # Add market-microstructure noise
    c_noisy = add_noise_quotes(c_grid, bid_ask_spread=0.002, seed=noise_seed)
    c_noisy = np.clip(c_noisy, 1e-8, None)

    records = []
    for i, k in enumerate(k_grid):
        for j, tau in enumerate(tau_grid):
            records.append({'k': k, 'tau': tau, 'c': c_noisy[i, j]})
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Pipeline A: Fengler RBF + monotonicity post-processing
# ---------------------------------------------------------------------------

def pipeline_a_fengler(raw_quotes_df, k_grid, tau_grid):
    """Fit a call-price surface via RBF interpolation.

    Steps
    -----
    1. Fit scipy RBFInterpolator (thin-plate-spline) to scattered (k, tau, c).
    2. Evaluate on (k_grid x tau_grid).
    3. Post-process: clip to non-negative, enforce non-decreasing total variance
       in tau via isotonic-regression-style repair.

    Parameters
    ----------
    raw_quotes_df : pd.DataFrame with columns [k, tau, c].
    k_grid        : 1-D array (n_k,).
    tau_grid      : 1-D array (n_tau,).

    Returns
    -------
    c_grid : ndarray (n_k, n_tau) of call prices.
    """
    pts, vals = _df_to_scattered(raw_quotes_df)

    # RBF interpolation (thin-plate spline in 2D)
    rbf = RBFInterpolator(pts, vals, kernel='thin_plate_spline', degree=1, smoothing=1e-4)

    KK, TT = np.meshgrid(k_grid, tau_grid, indexing='ij')
    query_pts = np.column_stack([KK.ravel(), TT.ravel()])
    c_flat = rbf(query_pts)
    c_grid = c_flat.reshape(len(k_grid), len(tau_grid))

    # --- Monotonicity post-processing ------------------------------------
    # (1) Clip to intrinsic value and positivity
    for i, k in enumerate(k_grid):
        intrinsic = max(1.0 - np.exp(k), 0.0)
        c_grid[i, :] = np.clip(c_grid[i, :], intrinsic + 1e-8, None)

    # (2) Enforce non-decreasing total variance in tau (calendar arbitrage repair)
    try:
        w_grid = surface_price_to_var(c_grid, k_grid)
        for i in range(len(k_grid)):
            cummax = np.maximum.accumulate(w_grid[i, :])
            w_grid[i, :] = cummax
        c_grid = surface_var_to_price(w_grid, k_grid)
    except Exception:
        pass

    return c_grid


# ---------------------------------------------------------------------------
# Pipeline B: Cohen convex projection
# ---------------------------------------------------------------------------

def pipeline_b_cohen(raw_quotes_df, k_grid, tau_grid):
    """Fit a call-price surface via convex projection onto the arbitrage-free cone.

    Uses CVXPY to solve a weighted least-squares problem subject to
    linear arbitrage-free constraints (floor, calendar spread, approximate
    butterfly via convexity in k).

    Parameters
    ----------
    raw_quotes_df : pd.DataFrame with columns [k, tau, c].
    k_grid        : 1-D array (n_k,).
    tau_grid      : 1-D array (n_tau,).

    Returns
    -------
    c_grid : ndarray (n_k, n_tau) of call prices.
    """
    import cvxpy as cp

    n_k = len(k_grid)
    n_tau = len(tau_grid)

    # Start from Pipeline A as a warm-start / reference
    c_init = pipeline_a_fengler(raw_quotes_df, k_grid, tau_grid)
    c_init = np.clip(c_init, 1e-8, None)

    # Decision variable: total-variance surface (positive)
    try:
        w_init = surface_price_to_var(c_init, k_grid)
    except Exception:
        w_init = 0.04 * np.ones((n_k, n_tau))

    W = cp.Variable((n_k, n_tau), value=w_init)

    # Objective: ||W - W_init||_F^2
    obj = cp.Minimize(cp.sum_squares(W - w_init))

    constraints = [
        W >= 1e-4,                               # floor: w > 0
    ]

    # Calendar: non-decreasing in tau
    for i in range(n_k):
        for j in range(n_tau - 1):
            constraints.append(W[i, j + 1] >= W[i, j])

    # Convexity in k (approximate butterfly no-arbitrage):
    # second difference >= 0 for each tau slice
    for j in range(n_tau):
        for i in range(1, n_k - 1):
            h_b = k_grid[i] - k_grid[i - 1]
            h_f = k_grid[i + 1] - k_grid[i]
            constraints.append(
                W[i - 1, j] / h_b - W[i, j] * (1 / h_b + 1 / h_f) + W[i + 1, j] / h_f >= 0
            )

    prob = cp.Problem(obj, constraints)
    try:
        prob.solve(solver=cp.CLARABEL, warm_start=True)
    except Exception:
        try:
            prob.solve(solver=cp.SCS, warm_start=True)
        except Exception:
            return c_init

    if W.value is None:
        return c_init

    w_proj = np.clip(W.value, 1e-8, None)
    c_grid = surface_var_to_price(w_proj, k_grid)
    return c_grid


# ---------------------------------------------------------------------------
# Panel builder
# ---------------------------------------------------------------------------

def build_surface_panel(dates, raw_data_dict, k_grid, tau_grid, pipeline='A'):
    """Apply a pipeline to each day in raw_data_dict and return a 3-D panel.

    Parameters
    ----------
    dates        : list of date objects (length n_days).
    raw_data_dict: dict as returned by load_or_synthetic / generate_daily_surfaces.
                   Must contain key 'surfaces' (n_days, n_k, n_tau) of total var.
    k_grid       : 1-D array (n_k,).
    tau_grid     : 1-D array (n_tau,).
    pipeline     : 'A' (Fengler) or 'B' (Cohen).

    Returns
    -------
    panel : ndarray (n_days, n_k, n_tau) of call-price surfaces.
    """
    pipeline_fn = pipeline_a_fengler if pipeline.upper() == 'A' else pipeline_b_cohen

    surfaces_wvar = raw_data_dict['surfaces']   # (n_days, n_k, n_tau)
    n_days = len(dates)
    n_k = len(k_grid)
    n_tau = len(tau_grid)
    panel = np.empty((n_days, n_k, n_tau))

    for t in range(n_days):
        df = _synthetic_surface_to_df(surfaces_wvar[t], k_grid, tau_grid, noise_seed=t)
        panel[t] = pipeline_fn(df, k_grid, tau_grid)

    return panel
