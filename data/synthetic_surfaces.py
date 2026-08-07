"""Synthetic implied-volatility surface generation via SSVI parametrisation."""

import numpy as np
from datetime import date, timedelta

DEFAULT_K_GRID = np.linspace(-1.5, 0.5, 41)
DEFAULT_TAU_GRID = np.logspace(np.log10(7 / 365), np.log10(2.0), 21)


# ---------------------------------------------------------------------------
# Core SSVI surface
# ---------------------------------------------------------------------------

def generate_ssvi_surface(k_grid, tau_grid, theta_func, rho, phi_func, seed=None):
    """Return total-variance surface w(k,tau) of shape (n_k, n_tau).

    SSVI formula:
        w(k,tau) = theta/2 * (1 + rho*phi*k + sqrt((phi*k + rho)**2 + 1 - rho**2))

    Parameters
    ----------
    k_grid      : 1-D array of log-moneyness values.
    tau_grid    : 1-D array of maturities (years).
    theta_func  : callable tau -> ATM total variance theta(tau).
    rho         : correlation parameter in (-1, 1).
    phi_func    : callable tau -> skew parameter phi(tau).
    seed        : optional RNG seed (unused here, kept for API symmetry).
    """
    n_k = len(k_grid)
    n_tau = len(tau_grid)
    w = np.empty((n_k, n_tau))
    for j, tau in enumerate(tau_grid):
        theta = theta_func(tau)
        phi = phi_func(tau)
        disc = np.sqrt((phi * k_grid + rho) ** 2 + 1.0 - rho ** 2)
        w[:, j] = theta / 2.0 * (1.0 + rho * phi * k_grid + disc)
    return w


# ---------------------------------------------------------------------------
# Multi-day panel generators
# ---------------------------------------------------------------------------

def _make_theta_func(theta0):
    """Power-law theta(tau) = theta0 * tau^0.5 (simple Heston-like term structure)."""
    def theta_func(tau):
        return theta0 * np.sqrt(tau)
    return theta_func


def _make_phi_func(phi0):
    """phi(tau) = phi0 / sqrt(theta(tau)) scaled by a constant."""
    def phi_func(tau):
        return phi0 / np.sqrt(np.sqrt(tau) + 1e-6)
    return phi_func


def generate_daily_surfaces(n_days=252, k_grid=None, tau_grid=None, seed=42, regime='calm'):
    """Generate a panel of n_days SSVI surfaces with AR(1) random-walk params.

    Parameters
    ----------
    n_days   : number of trading days.
    k_grid   : log-moneyness grid (default DEFAULT_K_GRID).
    tau_grid : maturity grid (default DEFAULT_TAU_GRID).
    seed     : RNG seed.
    regime   : 'calm' or 'stress'.

    Returns
    -------
    dict with keys:
        dates     - list of date objects
        surfaces  - ndarray (n_days, n_k, n_tau) of total-variance values
        metadata  - dict with param series and grid info
    """
    rng = np.random.default_rng(seed)
    if k_grid is None:
        k_grid = DEFAULT_K_GRID
    if tau_grid is None:
        tau_grid = DEFAULT_TAU_GRID

    # Regime-dependent parameters
    if regime == 'calm':
        theta0_init = 0.04
        phi0_init = 1.0
        rho_init = -0.7
        theta_sigma = 0.003
        phi_sigma = 0.04
        theta_ar = 0.98
        phi_ar = 0.97
    else:  # stress
        theta0_init = 0.08
        phi0_init = 1.4
        rho_init = -0.85
        theta_sigma = 0.008
        phi_sigma = 0.10
        theta_ar = 0.95
        phi_ar = 0.93

    theta0_series = np.empty(n_days)
    phi0_series = np.empty(n_days)
    rho_series = np.full(n_days, rho_init)

    theta0_series[0] = theta0_init
    phi0_series[0] = phi0_init

    for t in range(1, n_days):
        theta0_series[t] = (
            theta_ar * theta0_series[t - 1]
            + (1 - theta_ar) * theta0_init
            + theta_sigma * rng.standard_normal()
        )
        theta0_series[t] = np.clip(theta0_series[t], 0.005, 0.50)

        phi0_series[t] = (
            phi_ar * phi0_series[t - 1]
            + (1 - phi_ar) * phi0_init
            + phi_sigma * rng.standard_normal()
        )
        phi0_series[t] = np.clip(phi0_series[t], 0.1, 4.0)

    n_k, n_tau = len(k_grid), len(tau_grid)
    surfaces = np.empty((n_days, n_k, n_tau))

    start = date(2020, 1, 2)
    dates = [start + timedelta(days=int(d * 365 / 252)) for d in range(n_days)]

    for t in range(n_days):
        surfaces[t] = generate_ssvi_surface(
            k_grid, tau_grid,
            _make_theta_func(theta0_series[t]),
            rho_series[t],
            _make_phi_func(phi0_series[t]),
        )

    metadata = {
        'theta0_series': theta0_series,
        'phi0_series': phi0_series,
        'rho_series': rho_series,
        'k_grid': k_grid,
        'tau_grid': tau_grid,
        'regime': regime,
    }
    return {'dates': dates, 'surfaces': surfaces, 'metadata': metadata}


def generate_stress_episode(n_days=20, k_grid=None, tau_grid=None, seed=42):
    """Short stress episode with rapidly rising ATM vol and increasing skew.

    Returns same dict structure as generate_daily_surfaces.
    """
    return generate_daily_surfaces(
        n_days=n_days, k_grid=k_grid, tau_grid=tau_grid, seed=seed, regime='stress'
    )


# ---------------------------------------------------------------------------
# Noise
# ---------------------------------------------------------------------------

def add_noise_quotes(surface, bid_ask_spread=0.002, seed=None):
    """Add bid/ask noise to a total-variance surface.

    Parameters
    ----------
    surface        : ndarray, total-variance values.
    bid_ask_spread : half-spread in vol units (default 0.2 vol pts).
    seed           : RNG seed.

    Returns
    -------
    ndarray of same shape with small noise perturbation.
    """
    rng = np.random.default_rng(seed)
    noise = rng.uniform(-bid_ask_spread / 2.0, bid_ask_spread / 2.0, size=surface.shape)
    return np.clip(surface + noise, 1e-6, None)
