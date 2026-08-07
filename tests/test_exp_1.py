"""Pytest tests for Experiment 1.

12 tests covering geometry, certificate, KL diagnostics, and boundary layer.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest
import mpmath

from src.geometry.total_variance import (
    butterfly_g,
    butterfly_g_derivative,
    svi_total_variance,
    ssvi_w_k,
    ssvi_w_kk,
    window_functional_bf,
    window_functional_fl,
)
from src.certificate.prop_3_3 import (
    butterfly_g_mpmath,
    compute_svi_derivatives_mpmath,
    certificate_check_interval,
    run_proposition_3_3_certificate,
    expanded_certificate_search,
)
from src.kl.truncation import (
    define_covariance_operator,
    kl_truncation_error,
    run_kl_diagnostics,
)
from src.boundary.half_law import (
    generate_boundary_state,
    one_step_gaussian_shock,
)

# ---------------------------------------------------------------------------
# Shared fixtures / parameters
# ---------------------------------------------------------------------------

THETA = 0.2
RHO = -0.7
PHI = 1.5

# Parameters that produce butterfly violations near k=1.75010
# (SVI with high curvature and positive skew)
THETA_VIO = 0.2
RHO_VIO = 0.7
PHI_VIO = 8.0


# ---------------------------------------------------------------------------
# 1. Butterfly g positive for a standard well-behaved surface point
# ---------------------------------------------------------------------------

def test_butterfly_g_positive_standard():
    """g >= 0 at k=0 for a standard SVI surface (no arbitrage expected)."""
    k = 0.0
    w = svi_total_variance(k, THETA, RHO, PHI)
    wk = ssvi_w_k(k, THETA, RHO, PHI)
    wkk = ssvi_w_kk(k, THETA, RHO, PHI)
    g = butterfly_g(float(w), float(wk), float(wkk), k)
    assert g >= 0.0, f"Expected g >= 0 at k=0, got {g}"


# ---------------------------------------------------------------------------
# 2. Butterfly g formula matches manual computation
# ---------------------------------------------------------------------------

def test_butterfly_g_formula():
    """butterfly_g matches a manually computed reference value."""
    w, wk, wkk, k = 0.1, 0.05, -0.02, 0.3
    A = 1.0 - k * wk / (2.0 * w)
    expected = A ** 2 - (wk ** 2 / 4.0) * (1.0 / w + 0.25) + wkk / 2.0
    result = butterfly_g(w, wk, wkk, k)
    assert abs(result - expected) < 1e-14, f"Formula mismatch: {result} vs {expected}"


# ---------------------------------------------------------------------------
# 3. SVI derivatives consistency via finite differences
# ---------------------------------------------------------------------------

def test_svi_derivatives_consistency():
    """ssvi_w_k and ssvi_w_kk are consistent with numerical differentiation."""
    k0 = 0.5
    h = 1e-5

    w_plus = float(svi_total_variance(k0 + h, THETA, RHO, PHI))
    w_minus = float(svi_total_variance(k0 - h, THETA, RHO, PHI))
    w_centre = float(svi_total_variance(k0, THETA, RHO, PHI))

    fd_wk = (w_plus - w_minus) / (2.0 * h)
    fd_wkk = (w_plus - 2.0 * w_centre + w_minus) / h ** 2

    wk = float(ssvi_w_k(k0, THETA, RHO, PHI))
    wkk = float(ssvi_w_kk(k0, THETA, RHO, PHI))

    assert abs(wk - fd_wk) < 1e-8, f"w_k FD mismatch: {wk} vs {fd_wk}"
    assert abs(wkk - fd_wkk) < 1e-5, f"w_kk FD mismatch: {wkk} vs {fd_wkk}"


# ---------------------------------------------------------------------------
# 4. Butterfly g derivative (Gateaux) matches finite-difference linearisation
# ---------------------------------------------------------------------------

def test_butterfly_g_derivative_finite_diff():
    """butterfly_g_derivative matches finite-difference Gateaux approximation."""
    k = 0.2
    eps = 1e-6
    w = float(svi_total_variance(k, THETA, RHO, PHI))
    wk = float(ssvi_w_k(k, THETA, RHO, PHI))
    wkk = float(ssvi_w_kk(k, THETA, RHO, PHI))

    # Perturbation: h = constant 1, h_k = 0, h_kk = 0
    h, h_k, h_kk = 0.03, 0.001, 0.0

    g0 = butterfly_g(w, wk, wkk, k)
    g_pert = butterfly_g(w + eps * h, wk + eps * h_k, wkk + eps * h_kk, k)
    fd_deriv = (g_pert - g0) / eps

    analytic_deriv = butterfly_g_derivative(w, wk, wkk, k, h, h_k, h_kk)
    assert abs(analytic_deriv - fd_deriv) < 1e-6, (
        f"Gateaux derivative mismatch: {analytic_deriv:.8f} vs FD {fd_deriv:.8f}"
    )


# ---------------------------------------------------------------------------
# 5. SVI total variance is positive and increasing for k near 0
# ---------------------------------------------------------------------------

def test_svi_total_variance_positive():
    """SVI total variance is strictly positive for all k in [-3, 3]."""
    k_grid = np.linspace(-3.0, 3.0, 300)
    w = svi_total_variance(k_grid, THETA, RHO, PHI)
    assert np.all(w > 0), "SVI total variance must be positive"


# ---------------------------------------------------------------------------
# 6. mpmath butterfly g matches numpy version at high precision
# ---------------------------------------------------------------------------

def test_butterfly_g_mpmath_matches_numpy():
    """butterfly_g_mpmath and butterfly_g agree to 1e-12 for a scalar."""
    k_val = 0.5
    w, wk, wkk = compute_svi_derivatives_mpmath(k_val, THETA, RHO, PHI, dps=50)
    g_mp = float(butterfly_g_mpmath(w, wk, wkk, mpmath.mpf(k_val), dps=50))
    g_np = butterfly_g(
        float(w), float(wk), float(wkk), k_val
    )
    assert abs(g_mp - g_np) < 1e-12, f"mpmath vs numpy g mismatch: {g_mp} vs {g_np}"


# ---------------------------------------------------------------------------
# 7. Certificate finds or confirms violation near k = 1.75010
# ---------------------------------------------------------------------------

def test_certificate_violating_point():
    """The certificate search around k=1.75010 produces g < 0 (certified or pointwise).

    Uses high-curvature positive-skew SVI parameters (rho=0.7, phi=8.0) where
    k=1.75010 lies inside the butterfly-arbitrage violation region.
    """
    result = run_proposition_3_3_certificate(
        k_candidate=1.75010,
        n_subintervals=500,   # reduced for speed in tests
        dps=50,
        theta=THETA_VIO,
        rho=RHO_VIO,
        phi=PHI_VIO,
    )
    # Either interval-certified or point-evaluation confirms g < 0
    assert result["certified_violation"] is True, (
        f"Expected violation at k≈1.75010, got: {result}"
    )
    assert result["g_value"] is not None
    assert result["g_value"] < 0.0, f"g should be negative at violation, got {result['g_value']}"


# ---------------------------------------------------------------------------
# 8. Expanded certificate search finds violations in (-2, 2)
# ---------------------------------------------------------------------------

def test_expanded_search_finds_violations():
    """expanded_certificate_search detects at least one g < 0 in (-2, 2).

    Uses violation parameters (rho=0.7, phi=8.0) where butterfly arbitrage exists.
    """
    result = expanded_certificate_search(
        k_range=(-2.0, 2.0), n_grid=500, theta=THETA_VIO, rho=RHO_VIO, phi=PHI_VIO
    )
    assert result["min_g"] < 0.0, f"Expected min_g < 0, got {result['min_g']}"
    assert np.any(result["violation_mask"]), "Expected at least one violation"


# ---------------------------------------------------------------------------
# 9. KL truncation error formula: empirical ≈ theoretical within 10%
# ---------------------------------------------------------------------------

def test_kl_truncation_error_formula():
    """Empirical KL truncation error equals sum of discarded eigenvalues within 10%."""
    eigvals, eigvecs = define_covariance_operator(n_modes=20, decay_rate=0.5, seed=0)
    result = kl_truncation_error(eigvals, eigvecs, n_samples=5000, q=5, seed=0)

    rel_diff = result["relative_difference"]
    assert rel_diff < 0.10, (
        f"KL truncation error relative difference {rel_diff:.4f} exceeds 10%"
    )


# ---------------------------------------------------------------------------
# 10. KL diagnostic runner returns expected keys and shapes
# ---------------------------------------------------------------------------

def test_kl_diagnostics_keys_and_shapes():
    """run_kl_diagnostics returns expected keys with correct array shapes."""
    diag = run_kl_diagnostics(n_modes=10, q_vals=[1, 3, 5], seed=7)

    assert "eigvals" in diag
    assert "explained_variance" in diag
    assert "truncation_results" in diag
    assert "samples" in diag

    assert len(diag["eigvals"]) == 10
    assert len(diag["explained_variance"]) == 10
    # Cumulative explained variance must end at 1.0
    assert abs(diag["explained_variance"][-1] - 1.0) < 1e-12
    assert set(diag["truncation_results"].keys()) == {1, 3, 5}


# ---------------------------------------------------------------------------
# 11. Boundary state generation produces positive values
# ---------------------------------------------------------------------------

def test_generate_boundary_state_positive():
    """generate_boundary_state returns strictly positive w-values."""
    k_grid = np.linspace(-2.0, 2.0, 100)
    w = generate_boundary_state(k_grid, tau_val=0.25, theta=THETA, rho=RHO, phi=PHI)
    assert np.all(w > 0), "Boundary state w must be positive"
    assert len(w) == len(k_grid)


# ---------------------------------------------------------------------------
# 12. One-step Gaussian shock preserves positivity for small noise
# ---------------------------------------------------------------------------

def test_one_step_gaussian_shock_small_noise():
    """one_step_gaussian_shock with tiny σ keeps w positive and close to input."""
    k_grid = np.linspace(-1.0, 1.0, 50)
    w0 = svi_total_variance(k_grid, THETA, RHO, PHI)
    w1 = one_step_gaussian_shock(w0, k_grid, drift_coeff=0.0, noise_sigma=1e-6,
                                  delta=0.01, seed=123)
    assert np.all(w1 > 0), "w must remain positive after tiny Gaussian shock"
    assert np.max(np.abs(w1 - w0) / w0) < 1e-4, "Shock with σ=1e-6 should barely move w"
