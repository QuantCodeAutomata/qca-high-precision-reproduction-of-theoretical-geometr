"""Arbitrage audit: butterfly, calendar, and floor margin checks.

Butterfly margin based on Durrleman's condition (2005):
    g(k, tau) = (1 - k*w_k/(2*w))^2 - (w_k^2/4)*(1/w + 1/4) + w_kk/2 >= 0

Calendar-spread margin:
    c(k, tau) = w_tau >= 0

Floor margin:
    f(k, tau) = w - m_floor >= 0
"""

import numpy as np


# ---------------------------------------------------------------------------
# Margin functions
# ---------------------------------------------------------------------------

def compute_butterfly_margins(w_grid, w_k_grid, w_kk_grid, k_grid):
    """Durrleman butterfly no-arbitrage density.

    Parameters
    ----------
    w_grid   : (n_k, n_tau) total-variance surface.
    w_k_grid : (n_k, n_tau) first k-derivative.
    w_kk_grid: (n_k, n_tau) second k-derivative.
    k_grid   : (n_k,) log-moneyness.

    Returns
    -------
    g_grid : (n_k, n_tau) butterfly margin (should be >= 0 for no arbitrage).
    """
    n_k, n_tau = w_grid.shape
    k_col = k_grid[:, np.newaxis]          # (n_k, 1) broadcast
    w = np.clip(w_grid, 1e-12, None)
    wk = w_k_grid
    wkk = w_kk_grid

    term1 = (1.0 - k_col * wk / (2.0 * w)) ** 2
    term2 = (wk ** 2 / 4.0) * (1.0 / w + 0.25)
    term3 = wkk / 2.0
    g_grid = term1 - term2 + term3
    return g_grid


def compute_calendar_margins(w_grid, w_tau_grid):
    """Calendar-spread margin: w_tau >= 0 for no calendar arbitrage.

    Parameters
    ----------
    w_grid     : (n_k, n_tau) total-variance surface.
    w_tau_grid : (n_k, n_tau) tau-derivative of w.

    Returns
    -------
    cal_grid : (n_k, n_tau), values of w_tau (should be >= 0).
    """
    return w_tau_grid.copy()


def compute_floor_margins(w_grid, m_floor=1e-3):
    """Floor margin: w >= m_floor.

    Returns
    -------
    floor_grid : (n_k, n_tau), values of w - m_floor (should be >= 0).
    """
    return w_grid - m_floor


# ---------------------------------------------------------------------------
# Full audit
# ---------------------------------------------------------------------------

def arbitrage_audit(w_grid, k_grid, tau_grid, D_k, D_kk, D_tau, m_floor=1e-3):
    """Run the full arbitrage audit on a single surface.

    Parameters
    ----------
    w_grid    : (n_k, n_tau) total-variance surface.
    k_grid    : (n_k,) log-moneyness.
    tau_grid  : (n_tau,) maturities.
    D_k       : sparse first-k-derivative operator (N x N).
    D_kk      : sparse second-k-derivative operator (N x N).
    D_tau     : sparse tau-derivative operator (N x N).
    m_floor   : minimum total variance.

    Returns
    -------
    dict with keys:
        butterfly_margins  : (n_k, n_tau)
        calendar_margins   : (n_k, n_tau)
        floor_margins      : (n_k, n_tau)
        violation_counts   : dict(butterfly, calendar, floor)
        ess_inf_g          : float, essential infimum of butterfly margins
    """
    n_k, n_tau = w_grid.shape
    w_flat = w_grid.ravel()

    wk_flat = D_k @ w_flat
    wkk_flat = D_kk @ w_flat
    wtau_flat = D_tau @ w_flat

    w_k_grid = wk_flat.reshape(n_k, n_tau)
    w_kk_grid = wkk_flat.reshape(n_k, n_tau)
    w_tau_grid = wtau_flat.reshape(n_k, n_tau)

    butterfly_margins = compute_butterfly_margins(w_grid, w_k_grid, w_kk_grid, k_grid)
    calendar_margins = compute_calendar_margins(w_grid, w_tau_grid)
    floor_margins = compute_floor_margins(w_grid, m_floor)

    violation_counts = {
        'butterfly': int(np.sum(butterfly_margins < 0)),
        'calendar': int(np.sum(calendar_margins < 0)),
        'floor': int(np.sum(floor_margins < 0)),
    }

    ess_inf_g = float(np.percentile(butterfly_margins, 5))

    return {
        'butterfly_margins': butterfly_margins,
        'calendar_margins': calendar_margins,
        'floor_margins': floor_margins,
        'violation_counts': violation_counts,
        'ess_inf_g': ess_inf_g,
    }


# ---------------------------------------------------------------------------
# State classifiers
# ---------------------------------------------------------------------------

def classify_boundary_state(ess_inf_g_series, threshold_pct=10):
    """Classify daily surfaces as 'near-boundary' based on butterfly margin.

    A surface is near-boundary if its essential infimum of g is in the
    bottom ``threshold_pct`` percentile of the series.

    Parameters
    ----------
    ess_inf_g_series : 1-D array of daily ess_inf_g values.
    threshold_pct    : percentile threshold (default 10 -> worst 10 %).

    Returns
    -------
    bool array, True where surface is near the arbitrage boundary.
    """
    ess_inf_g_series = np.asarray(ess_inf_g_series)
    cutoff = np.percentile(ess_inf_g_series, threshold_pct)
    return ess_inf_g_series <= cutoff


def classify_interior_state(min_margin_series, threshold_pct=50):
    """Classify daily surfaces as 'deep interior' based on minimum margin.

    A surface is deep-interior if its minimum margin is above the
    ``threshold_pct`` percentile of the series.

    Parameters
    ----------
    min_margin_series : 1-D array of daily minimum margin values.
    threshold_pct     : percentile threshold (default 50 -> top half).

    Returns
    -------
    bool array, True where surface is safely in the interior.
    """
    min_margin_series = np.asarray(min_margin_series)
    cutoff = np.percentile(min_margin_series, threshold_pct)
    return min_margin_series >= cutoff
