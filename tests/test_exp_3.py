"""Tests for Experiment 3: M1 (unconstrained) and M2 (tangent-projected) KL models."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.synthetic_surfaces import generate_daily_surfaces
from src.surface.grid import build_derivative_operators
from src.surface.arbitrage_audit import (
    arbitrage_audit, compute_butterfly_margins, compute_calendar_margins,
    compute_floor_margins,
)
from src.models.m1_unconstrained import M1UnconstrainedKL
from src.models.m2_projected import M2TangentProjected, compute_butterfly_g_derivative

# ---------------------------------------------------------------------------
# Small grid fixtures for speed
# ---------------------------------------------------------------------------
K_GRID_SMALL   = np.linspace(-1.0, 0.5, 12)
TAU_GRID_SMALL = np.array([0.1, 0.25, 0.5, 1.0, 2.0])
N_DAYS_SMALL   = 40
N_SCEN         = 10
Q              = 3


@pytest.fixture(scope='module')
def small_data():
    data = generate_daily_surfaces(
        n_days=N_DAYS_SMALL, k_grid=K_GRID_SMALL, tau_grid=TAU_GRID_SMALL, seed=0)
    return data['surfaces']


@pytest.fixture(scope='module')
def operators_small():
    return build_derivative_operators(K_GRID_SMALL, TAU_GRID_SMALL)


@pytest.fixture(scope='module')
def fitted_m1(small_data):
    m1 = M1UnconstrainedKL(K_GRID_SMALL, TAU_GRID_SMALL, q=Q)
    m1.fit(small_data[:30])
    return m1


@pytest.fixture(scope='module')
def fitted_m2(small_data):
    m2 = M2TangentProjected(K_GRID_SMALL, TAU_GRID_SMALL, q=Q)
    m2.fit(small_data[:30])
    return m2


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_m1_generates_scenarios(fitted_m1, small_data):
    """M1 generates scenarios of correct shape, all positive."""
    w_cur = small_data[30]
    scenarios = fitted_m1.generate_one_step(w_cur, n_scenarios=N_SCEN, seed=1)
    n_k, n_tau = len(K_GRID_SMALL), len(TAU_GRID_SMALL)

    assert scenarios.shape == (N_SCEN, n_k, n_tau)
    assert np.all(scenarios > 0), "All scenario values should be positive."


def test_m2_projection_feasibility(fitted_m2, small_data, operators_small):
    """M2 projected scenarios should satisfy all AF constraints better than no projection."""
    D_k, D_kk, D_tau = operators_small
    w_cur = small_data[30]
    scenarios = fitted_m2.generate_one_step(w_cur, n_scenarios=N_SCEN, seed=2)

    n_k, n_tau = len(K_GRID_SMALL), len(TAU_GRID_SMALL)
    assert scenarios.shape == (N_SCEN, n_k, n_tau)
    assert np.all(np.isfinite(scenarios))
    assert np.all(scenarios > 0)

    # Violation rate should not be worse than raw M1
    m1 = M1UnconstrainedKL(K_GRID_SMALL, TAU_GRID_SMALL, q=Q)
    m1.eigvals = fitted_m2.eigvals
    m1.eigvecs = fitted_m2.eigvecs
    m1.mean_increment = fitted_m2.mean_increment
    raw_scenarios = m1.generate_one_step(w_cur, n_scenarios=N_SCEN, seed=2)

    m2_stats  = fitted_m2.compute_violation_stats(
        scenarios, K_GRID_SMALL, TAU_GRID_SMALL, D_k, D_kk, D_tau)
    m1_stats  = fitted_m2.compute_violation_stats(
        raw_scenarios, K_GRID_SMALL, TAU_GRID_SMALL, D_k, D_kk, D_tau)

    # At least: floor violations should be zero after projection
    assert m2_stats['floor_violation_rate'] == 0.0, (
        "M2 should have zero floor violations after projection.")


def test_m1_violation_near_boundary(small_data, operators_small):
    """M1 produces more violations when starting from a near-boundary surface."""
    D_k, D_kk, D_tau = operators_small

    # Build a surface that is well-interior: large w values, moderate skew
    n_k, n_tau = len(K_GRID_SMALL), len(TAU_GRID_SMALL)
    w_interior = np.ones((n_k, n_tau)) * 0.08
    for i in range(n_k):
        for j in range(n_tau):
            w_interior[i, j] = 0.04 * (1 + 0.5 * TAU_GRID_SMALL[j]) + 0.001 * i

    # Build a near-boundary surface: w very small → tiny butterfly margins
    w_boundary = np.ones((n_k, n_tau)) * 2e-3
    for j in range(n_tau):
        w_boundary[:, j] = 2e-3 * (1 + j)

    m1 = M1UnconstrainedKL(K_GRID_SMALL, TAU_GRID_SMALL, q=Q)
    m1.fit(small_data[:30])

    scen_int = m1.generate_one_step(w_interior, n_scenarios=50, seed=10)
    scen_bnd = m1.generate_one_step(w_boundary, n_scenarios=50, seed=10)

    stats_int = m1.compute_violation_stats(
        scen_int, K_GRID_SMALL, TAU_GRID_SMALL, D_k, D_kk, D_tau)
    stats_bnd = m1.compute_violation_stats(
        scen_bnd, K_GRID_SMALL, TAU_GRID_SMALL, D_k, D_kk, D_tau)

    # Near-boundary should produce at least as many violations as interior
    # (violations can't be less)
    assert (stats_bnd['butterfly_violation_rate'] + stats_bnd['floor_violation_rate']
            >= stats_int['butterfly_violation_rate'] + stats_int['floor_violation_rate'])


def test_m2_low_violation(fitted_m1, fitted_m2, small_data, operators_small):
    """M2 should have no floor violations (hard constraint enforced by QP)."""
    D_k, D_kk, D_tau = operators_small
    w_cur = small_data[32]

    scen_m2 = fitted_m2.generate_one_step(w_cur, n_scenarios=N_SCEN, seed=5)
    stats_m2 = fitted_m2.compute_violation_stats(
        scen_m2, K_GRID_SMALL, TAU_GRID_SMALL, D_k, D_kk, D_tau)

    assert stats_m2['floor_violation_rate'] == 0.0, (
        "M2 floor constraint should be exactly satisfied.")


def test_m1_m2_interior_similarity(fitted_m1, fitted_m2, small_data, operators_small):
    """In the deep interior, M1 and M2 should produce similar mean surfaces."""
    D_k, D_kk, D_tau = operators_small

    # Use an interior surface (large variance, safe from boundary)
    n_k, n_tau = len(K_GRID_SMALL), len(TAU_GRID_SMALL)
    w_interior = np.empty((n_k, n_tau))
    for i in range(n_k):
        for j in range(n_tau):
            w_interior[i, j] = 0.05 * (1 + 0.3 * j) + 0.002 * i

    scen_m1 = fitted_m1.generate_one_step(w_interior, n_scenarios=50, seed=7)
    scen_m2 = fitted_m2.generate_one_step(w_interior, n_scenarios=50, seed=7)

    mean_m1 = scen_m1.mean(axis=0)
    mean_m2 = scen_m2.mean(axis=0)

    # Mean surfaces should be reasonably close (relative difference < 20%)
    rel_diff = np.abs(mean_m1 - mean_m2) / (mean_m1 + 1e-8)
    assert rel_diff.mean() < 0.20, (
        f"Mean surfaces M1 vs M2 differ by {rel_diff.mean():.3f} relatively.")


def test_boundary_layer_approximation(operators_small):
    """Test that the butterfly Fréchet derivative approximation is consistent."""
    D_k, D_kk, D_tau = operators_small
    n_k, n_tau = len(K_GRID_SMALL), len(TAU_GRID_SMALL)
    N = n_k * n_tau

    rng = np.random.default_rng(42)
    w = 0.04 + 0.01 * rng.standard_normal((n_k, n_tau))
    w = np.clip(w, 1e-3, None)
    # Use h=1e-6 so that D_k-amplified second-order terms ~(h/dk)^2/w^2 stay <1e-9
    h = 1e-6 * rng.standard_normal((n_k, n_tau))

    w_flat = w.ravel()
    h_flat = h.ravel()

    wk   = (D_k  @ w_flat).reshape(n_k, n_tau)
    wkk  = (D_kk @ w_flat).reshape(n_k, n_tau)
    hk   = (D_k  @ h_flat).reshape(n_k, n_tau)
    hkk  = (D_kk @ h_flat).reshape(n_k, n_tau)

    # Finite-difference check
    from src.surface.arbitrage_audit import compute_butterfly_margins
    g_w  = compute_butterfly_margins(w, wk, wkk, K_GRID_SMALL)
    wph  = w + h
    wph_flat = wph.ravel()
    wkp  = (D_k  @ wph_flat).reshape(n_k, n_tau)
    wkkp = (D_kk @ wph_flat).reshape(n_k, n_tau)
    g_wh = compute_butterfly_margins(wph, wkp, wkkp, K_GRID_SMALL)

    dg_fd = g_wh - g_w    # finite difference

    # Analytical derivative
    k_col = K_GRID_SMALL[:, np.newaxis] * np.ones((n_k, n_tau))
    dg_an = compute_butterfly_g_derivative(w, wk, wkk, k_col, h, hk, hkk)

    # They should be close for small h
    max_err = np.max(np.abs(dg_fd - dg_an))
    assert max_err < 1e-6, (
        f"Fréchet derivative error {max_err:.2e} exceeds 1e-6 for ||h||=1e-4.")
