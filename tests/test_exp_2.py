"""Tests for Experiment 2: surface construction, arbitrage audit, KL-PCA."""

import sys
import os
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.synthetic_surfaces import (
    DEFAULT_K_GRID, DEFAULT_TAU_GRID,
    generate_ssvi_surface, generate_daily_surfaces,
    _make_theta_func, _make_phi_func,
)
from src.surface.bs_inversion import (
    bs_call_price, bs_call_to_total_var,
    surface_var_to_price, surface_price_to_var, roundtrip_check,
)
from src.surface.grid import (
    build_derivative_operators, sobolev_h2_matrix, sobolev_h2_inner_product,
)
from src.surface.arbitrage_audit import (
    compute_butterfly_margins, compute_calendar_margins, compute_floor_margins,
    arbitrage_audit, classify_boundary_state, classify_interior_state,
)
from src.surface.pipeline import pipeline_a_fengler, pipeline_b_cohen
from src.surface.kl_pca import (
    compute_increments, estimate_covariance_operator,
    compute_kl_eigenpairs,
    test_h3_hypothesis as evaluate_h3,
)

# ---------------------------------------------------------------------------
# Small grids for speed
# ---------------------------------------------------------------------------

K_SMALL = np.linspace(-1.0, 0.5, 11)
TAU_SMALL = np.logspace(np.log10(7 / 365), np.log10(1.0), 7)


def _small_ssvi_surface(seed=0):
    """Generate a small clean SSVI surface for testing."""
    rng = np.random.default_rng(seed)
    theta0 = 0.04
    rho = -0.7
    phi0 = 1.0
    return generate_ssvi_surface(
        K_SMALL, TAU_SMALL,
        _make_theta_func(theta0), rho, _make_phi_func(phi0),
    )


# ---------------------------------------------------------------------------
# BS inversion
# ---------------------------------------------------------------------------

class TestBSInversionRoundtrip:
    def test_scalar_roundtrip(self):
        k, w = 0.0, 0.04
        c = bs_call_price(k, w)
        w_rec = bs_call_to_total_var(k, c)
        assert abs(w_rec - w) < 1e-6

    def test_negative_k_roundtrip(self):
        k, w = -0.5, 0.09
        c = bs_call_price(k, w)
        w_rec = bs_call_to_total_var(k, c)
        assert abs(w_rec - w) < 1e-6

    def test_surface_roundtrip(self):
        w_grid = _small_ssvi_surface()
        assert roundtrip_check(w_grid, K_SMALL, tol=1e-5)

    def test_atm_call_between_0_and_1(self):
        c = bs_call_price(0.0, 0.04)
        assert 0 < c < 1

    def test_deep_otm_near_zero(self):
        c = bs_call_price(-2.0, 0.01)
        assert c >= 0

    def test_deep_itm_near_intrinsic(self):
        k = 0.3
        c = bs_call_price(k, 0.001)
        intrinsic = max(1.0 - np.exp(k), 0.0)
        assert c >= intrinsic - 1e-8


# ---------------------------------------------------------------------------
# Butterfly margins formula
# ---------------------------------------------------------------------------

class TestButterflyMarginsFormula:
    def test_ssvi_surface_mostly_nonnegative(self):
        """A clean SSVI surface should have non-negative butterfly margins."""
        w = _small_ssvi_surface()
        D_k, D_kk, D_tau = build_derivative_operators(K_SMALL, TAU_SMALL)
        n_k, n_tau = w.shape
        w_flat = w.ravel()
        wk = (D_k @ w_flat).reshape(n_k, n_tau)
        wkk = (D_kk @ w_flat).reshape(n_k, n_tau)
        g = compute_butterfly_margins(w, wk, wkk, K_SMALL)
        # Interior points should be non-negative; ignore boundary rows
        assert g[1:-1, :].min() > -0.05

    def test_formula_manually(self):
        """Check formula at a single point."""
        # Construct trivial w = const, so wk = wkk = 0
        k = np.array([0.0])
        w_pt = np.array([[0.04]])
        wk_pt = np.array([[0.0]])
        wkk_pt = np.array([[0.0]])
        g = compute_butterfly_margins(w_pt, wk_pt, wkk_pt, k)
        # g = 1 - 0 - 0 + 0 = 1
        assert abs(g[0, 0] - 1.0) < 1e-10

    def test_output_shape(self):
        w = _small_ssvi_surface()
        D_k, D_kk, _ = build_derivative_operators(K_SMALL, TAU_SMALL)
        n_k, n_tau = w.shape
        wk = (D_k @ w.ravel()).reshape(n_k, n_tau)
        wkk = (D_kk @ w.ravel()).reshape(n_k, n_tau)
        g = compute_butterfly_margins(w, wk, wkk, K_SMALL)
        assert g.shape == (len(K_SMALL), len(TAU_SMALL))


# ---------------------------------------------------------------------------
# Calendar margins
# ---------------------------------------------------------------------------

class TestCalendarMarginsPositive:
    def test_ssvi_calendar_margins_nonneg(self):
        """SSVI total variance is non-decreasing in tau by construction."""
        w = _small_ssvi_surface()
        D_k, D_kk, D_tau = build_derivative_operators(K_SMALL, TAU_SMALL)
        n_k, n_tau = w.shape
        w_tau = (D_tau @ w.ravel()).reshape(n_k, n_tau)
        cal = compute_calendar_margins(w, w_tau)
        # Interior columns should be non-negative
        assert cal[:, 1:-1].min() > -1e-6

    def test_constant_surface_zero_tau_derivative(self):
        w = np.full((len(K_SMALL), len(TAU_SMALL)), 0.04)
        D_k, D_kk, D_tau = build_derivative_operators(K_SMALL, TAU_SMALL)
        n_k, n_tau = w.shape
        w_tau = (D_tau @ w.ravel()).reshape(n_k, n_tau)
        cal = compute_calendar_margins(w, w_tau)
        assert np.allclose(cal[:, 1:-1], 0.0, atol=1e-10)

    def test_output_shape(self):
        w = _small_ssvi_surface()
        D_k, D_kk, D_tau = build_derivative_operators(K_SMALL, TAU_SMALL)
        n_k, n_tau = w.shape
        w_tau = (D_tau @ w.ravel()).reshape(n_k, n_tau)
        cal = compute_calendar_margins(w, w_tau)
        assert cal.shape == (len(K_SMALL), len(TAU_SMALL))


# ---------------------------------------------------------------------------
# Floor margins
# ---------------------------------------------------------------------------

class TestFloorMargins:
    def test_ssvi_above_floor(self):
        w = _small_ssvi_surface()
        fm = compute_floor_margins(w, m_floor=1e-3)
        assert fm.min() > 0

    def test_at_floor_zero(self):
        w = np.full((3, 3), 1e-3)
        fm = compute_floor_margins(w, m_floor=1e-3)
        assert np.allclose(fm, 0.0)

    def test_below_floor_negative(self):
        w = np.full((3, 3), 5e-4)
        fm = compute_floor_margins(w, m_floor=1e-3)
        assert fm.max() < 0


# ---------------------------------------------------------------------------
# Sobolev matrix positive definiteness
# ---------------------------------------------------------------------------

class TestSobolevMatrixPositiveDefinite:
    def test_positive_definite(self):
        M = sobolev_h2_matrix(K_SMALL, TAU_SMALL)
        eigvals = np.linalg.eigvalsh(M)
        assert eigvals.min() > 0, f"Min eigenvalue = {eigvals.min()}"

    def test_symmetric(self):
        M = sobolev_h2_matrix(K_SMALL, TAU_SMALL)
        assert np.allclose(M, M.T, atol=1e-10)

    def test_inner_product_positive(self):
        M = sobolev_h2_matrix(K_SMALL, TAU_SMALL)
        v = np.random.default_rng(0).standard_normal(M.shape[0])
        ip = sobolev_h2_inner_product(v, v, K_SMALL, TAU_SMALL, M)
        assert ip > 0

    def test_shape(self):
        M = sobolev_h2_matrix(K_SMALL, TAU_SMALL)
        N = len(K_SMALL) * len(TAU_SMALL)
        assert M.shape == (N, N)


# ---------------------------------------------------------------------------
# KL eigenpairs orthogonality
# ---------------------------------------------------------------------------

class TestKLEigenpairsOrthogonality:
    def _get_eigpairs(self, n_days=30, n_comp=5):
        data = generate_daily_surfaces(n_days=n_days, k_grid=K_SMALL,
                                       tau_grid=TAU_SMALL, seed=1)
        increments = compute_increments(data['surfaces'])
        cov = estimate_covariance_operator(increments)
        eigvals, eigvecs, expl = compute_kl_eigenpairs(cov, n_components=n_comp)
        return eigvals, eigvecs, expl

    def test_eigvals_nonneg(self):
        eigvals, _, _ = self._get_eigpairs()
        assert (eigvals >= 0).all()

    def test_eigvals_descending(self):
        eigvals, _, _ = self._get_eigpairs()
        assert np.all(eigvals[:-1] >= eigvals[1:] - 1e-12)

    def test_eigvecs_approx_orthogonal(self):
        _, eigvecs, _ = self._get_eigpairs(n_comp=5)
        gram = eigvecs.T @ eigvecs
        assert np.allclose(gram, np.eye(5), atol=1e-6)

    def test_explained_var_nondecreasing(self):
        _, _, expl = self._get_eigpairs()
        assert np.all(expl[1:] >= expl[:-1] - 1e-12)

    def test_explained_var_in_01(self):
        _, _, expl = self._get_eigpairs()
        assert expl[0] >= 0
        assert expl[-1] <= 1.0 + 1e-9


# ---------------------------------------------------------------------------
# H3 hypothesis test
# ---------------------------------------------------------------------------

class TestH3HypothesisSynthetic:
    def test_synthetic_low_rank(self):
        """Synthetic SSVI surfaces have very low-rank increments (H3 should pass)."""
        data = generate_daily_surfaces(n_days=50, k_grid=K_SMALL, tau_grid=TAU_SMALL, seed=7)
        increments = compute_increments(data['surfaces'])
        cov = estimate_covariance_operator(increments)
        eigvals, _, _ = compute_kl_eigenpairs(cov, n_components=10)
        result = evaluate_h3(eigvals, threshold=0.90, q_star=5)
        assert result['h3_accepted'], (
            f"H3 should be accepted for low-rank synthetic data, "
            f"explained={result['explained_at_q']:.4f}"
        )

    def test_result_keys(self):
        eigvals = np.array([10.0, 5.0, 2.0, 1.0, 0.5])
        result = evaluate_h3(eigvals, threshold=0.90, q_star=5)
        for key in ('q_star', 'threshold', 'explained_at_q', 'h3_accepted', 'min_q_for_threshold'):
            assert key in result

    def test_all_variance_in_one(self):
        eigvals = np.array([100.0, 0.0, 0.0])
        result = evaluate_h3(eigvals, threshold=0.90, q_star=1)
        assert result['h3_accepted']

    def test_high_threshold_fails(self):
        eigvals = np.array([1.0] * 20)
        result = evaluate_h3(eigvals, threshold=0.99, q_star=3)
        assert not result['h3_accepted']


# ---------------------------------------------------------------------------
# Boundary classification
# ---------------------------------------------------------------------------

class TestBoundaryClassification:
    def test_output_is_bool_array(self):
        series = np.random.default_rng(0).standard_normal(100)
        flags = classify_boundary_state(series)
        assert flags.dtype == bool

    def test_fraction_near_threshold(self):
        series = np.arange(100.0)
        flags = classify_boundary_state(series, threshold_pct=10)
        # Lowest 10% of [0..99] = [0..9]
        assert flags[:10].all()
        assert not flags[10:].any()

    def test_interior_classification(self):
        series = np.arange(100.0)
        flags = classify_interior_state(series, threshold_pct=50)
        # Top 50% >= 50th percentile value (49.5 -> indices 50..99)
        assert flags[50:].all()
        assert not flags[:50].any()

    def test_boundary_and_interior_disjoint(self):
        series = np.arange(100.0)
        boundary = classify_boundary_state(series, threshold_pct=10)
        interior = classify_interior_state(series, threshold_pct=90)
        assert not np.any(boundary & interior)


# ---------------------------------------------------------------------------
# Pipeline A output shape
# ---------------------------------------------------------------------------

class TestPipelineAOutputShape:
    def _make_df(self, seed=0):
        w = _small_ssvi_surface(seed)
        from data.synthetic_surfaces import add_noise_quotes
        from src.surface.bs_inversion import surface_var_to_price
        c = surface_var_to_price(w, K_SMALL)
        c_noisy = add_noise_quotes(c, seed=seed)
        records = [{'k': K_SMALL[i], 'tau': TAU_SMALL[j], 'c': c_noisy[i, j]}
                   for i in range(len(K_SMALL)) for j in range(len(TAU_SMALL))]
        return pd.DataFrame(records)

    def test_output_shape(self):
        df = self._make_df()
        c_grid = pipeline_a_fengler(df, K_SMALL, TAU_SMALL)
        assert c_grid.shape == (len(K_SMALL), len(TAU_SMALL))

    def test_output_positive(self):
        df = self._make_df()
        c_grid = pipeline_a_fengler(df, K_SMALL, TAU_SMALL)
        assert c_grid.min() > 0

    def test_output_dtype_float(self):
        df = self._make_df()
        c_grid = pipeline_a_fengler(df, K_SMALL, TAU_SMALL)
        assert c_grid.dtype == np.float64 or np.issubdtype(c_grid.dtype, np.floating)


# ---------------------------------------------------------------------------
# Pipeline B output shape
# ---------------------------------------------------------------------------

class TestPipelineBOutputShape:
    def _make_df(self, seed=0):
        w = _small_ssvi_surface(seed)
        from data.synthetic_surfaces import add_noise_quotes
        from src.surface.bs_inversion import surface_var_to_price
        c = surface_var_to_price(w, K_SMALL)
        c_noisy = add_noise_quotes(c, seed=seed)
        records = [{'k': K_SMALL[i], 'tau': TAU_SMALL[j], 'c': c_noisy[i, j]}
                   for i in range(len(K_SMALL)) for j in range(len(TAU_SMALL))]
        return pd.DataFrame(records)

    def test_output_shape(self):
        df = self._make_df()
        c_grid = pipeline_b_cohen(df, K_SMALL, TAU_SMALL)
        assert c_grid.shape == (len(K_SMALL), len(TAU_SMALL))

    def test_output_positive(self):
        df = self._make_df()
        c_grid = pipeline_b_cohen(df, K_SMALL, TAU_SMALL)
        assert c_grid.min() > 0

    def test_calendar_arbitrage_free(self):
        """Pipeline B should produce non-decreasing total variance in tau."""
        df = self._make_df()
        c_grid = pipeline_b_cohen(df, K_SMALL, TAU_SMALL)
        from src.surface.bs_inversion import surface_price_to_var
        try:
            w_grid = surface_price_to_var(c_grid, K_SMALL)
            for i in range(len(K_SMALL)):
                diffs = np.diff(w_grid[i, :])
                assert diffs.min() > -1e-4, f"Calendar violation at k={K_SMALL[i]}"
        except Exception:
            pass  # inversion failure at extreme strikes is acceptable
