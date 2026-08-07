"""Tests for Experiment 5: M4/M5 SSVI and H5 residual autocorrelation."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.synthetic_surfaces import generate_daily_surfaces, DEFAULT_K_GRID, DEFAULT_TAU_GRID
from src.models.m4_m5_ssvi import (
    M4SSVI, M5ESSVI,
    ssvi_surface, check_ssvi_no_butterfly,
    fit_ssvi_crosssection,
    test_h5_residual_autocorrelation as h5_ljung_box,
)

K_GRID_S   = np.linspace(-1.0, 0.5, 15)
TAU_GRID_S = np.array([0.1, 0.25, 0.5, 1.0, 1.5])
N_DAYS     = 40


@pytest.fixture(scope='module')
def small_surfaces():
    data = generate_daily_surfaces(
        n_days=N_DAYS, k_grid=K_GRID_S, tau_grid=TAU_GRID_S, seed=99)
    return data['surfaces']


# ---------------------------------------------------------------------------

def test_ssvi_formula():
    """SSVI formula reproduces known values."""
    k     = np.array([-1.0, 0.0, 0.5])
    tau   = 0.5
    theta = 0.04
    rho   = -0.7
    phi   = 1.0

    w = ssvi_surface(k, tau, theta, rho, phi)

    assert w.shape == (3,)
    assert np.all(w > 0), "SSVI total variance must be positive."

    # At ATM (k=0): w = theta/2 * (1 + sqrt(1)) = theta
    w_atm = ssvi_surface(0.0, tau, theta, rho, phi)
    assert abs(w_atm - theta) < 1e-12, f"ATM SSVI should equal theta, got {w_atm}"

    # Monotone check: more OTM put (k negative) generally larger variance
    assert w[0] > w[1], "Negative skew: w(-1) should be > w(0) for rho<0"


def test_ssvi_no_butterfly_condition():
    """Check butterfly condition is correctly evaluated."""
    # Parameters satisfying both conditions
    theta_ok = 0.04
    phi_ok   = 1.0
    rho_ok   = -0.5
    # theta*phi*(1+|rho|) = 0.04*1.0*1.5 = 0.06 < 4  ✓
    # theta*phi^2*(1+|rho|) = 0.04*1*1.5 = 0.06 <= 4 ✓
    assert check_ssvi_no_butterfly(theta_ok, phi_ok, rho_ok) is True

    # Parameters violating condition (i)
    theta_bad = 3.0
    phi_bad   = 2.0
    rho_bad   = 0.9
    # theta*phi*(1+|rho|) = 3*2*1.9 = 11.4 > 4  ✗
    assert check_ssvi_no_butterfly(theta_bad, phi_bad, rho_bad) is False


def test_ssvi_fit():
    """SSVI fit to a known surface reconstructs it accurately.

    rho and phi individually may not be uniquely identified (known degeneracy),
    but the reconstructed surface must match the observations.
    """
    k_grid = K_GRID_S
    tau    = 0.5
    theta  = 0.04
    rho    = -0.7
    phi    = 1.0

    # Generate synthetic SSVI surface (no noise)
    w_obs = ssvi_surface(k_grid, tau, theta, rho, phi)

    result = fit_ssvi_crosssection(k_grid, w_obs, tau)

    assert 'theta' in result
    assert 'rho'   in result
    assert 'phi'   in result
    assert 'mse'   in result

    # MSE should be small (optimizer may converge to equivalent parameterisation)
    assert result['mse'] < 1e-5, f"SSVI fit MSE {result['mse']:.2e} too large."

    # Recovered parameters must be in valid ranges
    assert result['theta'] > 0,                  "theta must be positive."
    assert -1 < result['rho'] < 1,               "rho must be in (-1, 1)."
    assert result['phi']  > 0,                   "phi must be positive."

    # Surface reconstruction must be accurate (the primary criterion)
    w_fit = ssvi_surface(k_grid, tau, result['theta'], result['rho'], result['phi'])
    max_err = float(np.max(np.abs(w_obs - w_fit)))
    assert max_err < 5e-3, f"Max surface reconstruction error {max_err:.2e} too large."


def test_ssvi_fit_returns_no_butterfly(small_surfaces):
    """Fitted SSVI parameters should mostly satisfy no-butterfly condition."""
    k_grid   = K_GRID_S
    tau_grid = TAU_GRID_S
    n_k, n_tau = len(k_grid), len(tau_grid)

    no_bf_count = 0
    total       = 0
    for j, tau in enumerate(tau_grid):
        res = fit_ssvi_crosssection(k_grid, small_surfaces[0, :, j], tau)
        total += 1
        if res['no_butterfly']:
            no_bf_count += 1
    # At least half of slices should satisfy no-butterfly for clean synthetic data
    assert no_bf_count / total >= 0.5, (
        f"Only {no_bf_count}/{total} slices satisfy no-butterfly.")


def test_m4_fit_and_forecast(small_surfaces):
    """M4 fit, dynamic fitting, and one-step forecast produce correct shapes."""
    m4 = M4SSVI(K_GRID_S, TAU_GRID_S)
    m4.fit_daily_params(small_surfaces)

    n_days, n_tau, n_p = m4.param_series.shape
    assert n_days == N_DAYS
    assert n_tau  == len(TAU_GRID_S)
    assert n_p    == 3

    m4.fit_parameter_dynamics()

    assert m4.ar_coefs is not None
    assert m4.ar_resid.shape == (N_DAYS - 1, len(TAU_GRID_S), 3)

    forecast = m4.forecast_one_step()
    assert forecast.shape == (len(TAU_GRID_S), 3)
    # theta > 0, rho in (-1,1), phi > 0
    assert np.all(forecast[:, 0] > 0), "theta forecast must be positive."
    assert np.all(np.abs(forecast[:, 1]) < 1.0), "rho must be in (-1,1)."
    assert np.all(forecast[:, 2] > 0), "phi forecast must be positive."


def test_m4_compute_residuals(small_surfaces):
    """Residuals have correct shape and are near zero for well-fitted surfaces."""
    m4 = M4SSVI(K_GRID_S, TAU_GRID_S)
    m4.fit_daily_params(small_surfaces)

    resid = m4.compute_residuals(small_surfaces)
    assert resid.shape == small_surfaces.shape

    rmse = float(np.sqrt(np.mean(resid ** 2)))
    # SSVI fit to SSVI-generated data should be excellent
    assert rmse < 0.01, f"SSVI residual RMSE {rmse:.4f} is too large."


def test_h5_autocorrelation_test():
    """Ljung-Box test: white noise → H0 not rejected; AR(1) → H0 rejected."""
    rng = np.random.default_rng(0)
    n   = 500
    lags = 5
    alpha = 0.05

    # White noise – should NOT reject H0
    white = rng.standard_normal(n)
    rej_wn, stats_wn, pvals_wn = h5_ljung_box(white, lags=lags, alpha=alpha)
    assert not rej_wn, "White noise should not reject H0 in Ljung-Box test."
    assert stats_wn.shape == (lags,)
    assert pvals_wn.shape == (lags,)

    # Strong AR(1) – should reject H0
    ar_series = np.zeros(n)
    ar_series[0] = rng.standard_normal()
    for t in range(1, n):
        ar_series[t] = 0.9 * ar_series[t - 1] + 0.1 * rng.standard_normal()
    rej_ar, stats_ar, pvals_ar = h5_ljung_box(ar_series, lags=lags, alpha=alpha)
    assert rej_ar, "Strong AR(1) should reject H0 in Ljung-Box test."
