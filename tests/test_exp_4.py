"""Tests for Experiment 4: M3 price-projected KL model."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.synthetic_surfaces import generate_daily_surfaces
from src.surface.grid import build_derivative_operators
from src.surface.bs_inversion import bs_call_price
from src.models.m3_price_projected import (
    M3PriceProjected,
    build_price_constraint_matrices,
    project_to_admissible_price_set,
)

K_GRID   = np.linspace(-1.0, 0.5, 10)
TAU_GRID = np.array([0.1, 0.25, 0.5, 1.0])
N_K, N_TAU = len(K_GRID), len(TAU_GRID)
N        = N_K * N_TAU
M_FLOOR  = 1e-3
M_BAR    = 4.0

N_DAYS = 30
Q      = 3
N_SCEN = 5


@pytest.fixture(scope='module')
def small_surfaces():
    data = generate_daily_surfaces(
        n_days=N_DAYS, k_grid=K_GRID, tau_grid=TAU_GRID, seed=7)
    return data['surfaces']


@pytest.fixture(scope='module')
def constraint_matrices():
    return build_price_constraint_matrices(K_GRID, TAU_GRID, M_FLOOR, M_BAR)


@pytest.fixture(scope='module')
def fitted_m3(small_surfaces):
    m3 = M3PriceProjected(K_GRID, TAU_GRID, q=Q, m_floor=M_FLOOR, M_bar=M_BAR)
    m3.fit(small_surfaces[:20])
    return m3


# ---------------------------------------------------------------------------

def test_price_constraint_matrices(constraint_matrices):
    """Check shapes and basic properties of price constraint matrices."""
    price_lo, price_hi, D_tau_mat, L_k_mat = constraint_matrices

    assert price_lo.shape == (N,)
    assert price_hi.shape == (N,)

    # Calendar: n_k * (n_tau - 1) rows
    assert D_tau_mat.shape[0] == N_K * (N_TAU - 1)
    assert D_tau_mat.shape[1] == N

    # Butterfly: n_tau * (n_k - 2) rows
    assert L_k_mat.shape[0] == N_TAU * (N_K - 2)
    assert L_k_mat.shape[1] == N

    # Lower bound should be non-negative (call prices can't be negative)
    assert np.all(price_lo >= 0)

    # Upper bound should be at most 1 (forward-normalised)
    assert np.all(price_hi <= 1.0 + 1e-12)

    # Floor should be < ceiling everywhere
    assert np.all(price_lo < price_hi)


def test_price_lo_matches_intrinsic(constraint_matrices):
    """Verify price_lo is at least the intrinsic value."""
    price_lo, *_ = constraint_matrices
    for i, k in enumerate(K_GRID):
        intrinsic = max(1.0 - np.exp(k), 0.0)
        lo_slice = price_lo[i * N_TAU:(i + 1) * N_TAU]
        assert np.all(lo_slice >= intrinsic - 1e-10), (
            f"k={k:.2f}: price_lo {lo_slice.min():.6f} < intrinsic {intrinsic:.6f}")


def test_m3_exact_feasibility(fitted_m3, small_surfaces, constraint_matrices):
    """M3 projected scenarios should satisfy price constraints exactly."""
    price_lo, price_hi, D_tau_mat, L_k_mat = constraint_matrices
    from src.surface.bs_inversion import surface_var_to_price

    w_cur = small_surfaces[20]
    scenarios = fitted_m3.generate_one_step(w_cur, n_scenarios=N_SCEN, seed=3)

    assert scenarios.shape == (N_SCEN, N_K, N_TAU)
    assert np.all(np.isfinite(scenarios))
    assert np.all(scenarios > 0)

    for s in range(N_SCEN):
        c_s = surface_var_to_price(scenarios[s], K_GRID).ravel()
        # Floor
        assert np.all(c_s >= price_lo - 1e-4), \
            f"Scenario {s}: price below floor at some nodes."
        # Ceiling
        assert np.all(c_s <= price_hi + 1e-4), \
            f"Scenario {s}: price above ceiling at some nodes."
        # Calendar (D_tau_mat @ c >= 0)
        cal_vals = D_tau_mat @ c_s
        assert np.all(cal_vals >= -1e-4), \
            f"Scenario {s}: calendar constraint violated: min={cal_vals.min():.6f}"
        # Butterfly (L_k_mat @ c >= 0)
        bf_vals = L_k_mat @ c_s
        assert np.all(bf_vals >= -1e-4), \
            f"Scenario {s}: butterfly constraint violated: min={bf_vals.min():.6f}"


def test_m3_projection_quality(constraint_matrices):
    """Projected call prices should be close to the input when input is near-feasible."""
    price_lo, price_hi, D_tau_mat, L_k_mat = constraint_matrices

    # Construct a feasible call price vector
    c_in = np.empty(N)
    for i, k in enumerate(K_GRID):
        c_lo = price_lo[i * N_TAU:(i + 1) * N_TAU]
        for j in range(N_TAU):
            c_in[i * N_TAU + j] = c_lo[j] + 0.01 * (j + 1)  # slightly above floor

    # Ensure calendar monotonicity manually
    for i in range(N_K):
        for j in range(1, N_TAU):
            c_in[i * N_TAU + j] = max(c_in[i * N_TAU + j], c_in[i * N_TAU + j - 1] + 1e-5)

    # Project
    c_proj = project_to_admissible_price_set(c_in, price_lo, price_hi, D_tau_mat, L_k_mat)

    # Should be close to input (small perturbation from projection)
    rel_err = np.mean(np.abs(c_proj - c_in)) / (np.mean(np.abs(c_in)) + 1e-10)
    assert rel_err < 0.10, f"Projection moved prices by {rel_err:.3f} relatively."

    # All constraints must be satisfied after projection
    assert np.all(c_proj >= price_lo - 1e-4)
    assert np.all(c_proj <= price_hi + 1e-4)
    assert np.all(D_tau_mat @ c_proj >= -1e-4)
    assert np.all(L_k_mat   @ c_proj >= -1e-4)
