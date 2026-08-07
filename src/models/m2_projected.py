"""Model M2: Tangent-projected KL simulation.

One-step increments are first drawn from the M1 KL distribution and then
projected onto the linearised arbitrage-free cone at the current surface.
The projection solves a QP:

    min  0.5 ||delta - hat_delta||^2
    s.t. floor, calendar and linearised butterfly constraints

The butterfly constraint is linearised via the Fréchet derivative Dg[w](delta).
"""

import os
import sys

import numpy as np
import scipy.sparse as sp
import cvxpy as cp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.models.m1_unconstrained import M1UnconstrainedKL

DEFAULT_K_GRID = np.linspace(-1.5, 0.5, 41)
DEFAULT_TAU_GRID = np.logspace(np.log10(7 / 365), np.log10(2.0), 21)


# ---------------------------------------------------------------------------
# Fréchet derivative of Durrleman's g
# ---------------------------------------------------------------------------

def compute_butterfly_g_derivative(w, w_k, w_kk, k, h, h_k, h_kk):
    """Compute directional derivative Dg[w](h) of the butterfly margin g.

    g(k,tau) = (1 - k*w_k/(2*w))^2 - (w_k^2/4)*(1/w + 1/4) + w_kk/2

    Parameters
    ----------
    w, w_k, w_kk : values (or arrays) of surface and its k-derivatives.
    k             : log-moneyness value(s).
    h, h_k, h_kk  : perturbation and its k-derivatives.

    Returns
    -------
    Scalar or array: Dg[w](h) = ∂g/∂w * h + ∂g/∂w_k * h_k + ∂g/∂w_kk * h_kk
    """
    w = np.asarray(w, dtype=float)
    w_safe = np.clip(w, 1e-12, None)
    A = 1.0 - k * w_k / (2.0 * w_safe)

    dg_dw   = A * k * w_k / w_safe**2 + w_k**2 / (4.0 * w_safe**2)
    dg_dwk  = -A * k / w_safe - w_k * (1.0 / w_safe + 0.25) / 2.0
    dg_dwkk = 0.5

    return dg_dw * h + dg_dwk * h_k + dg_dwkk * h_kk


# ---------------------------------------------------------------------------
# Helper: build butterfly linearisation matrix
# ---------------------------------------------------------------------------

def _build_butterfly_linear_matrix(w_flat, k_grid, D_k, D_kk):
    """Build A_bf such that A_bf @ delta ≈ Dg[w](delta) pointwise.

    A_bf = diag(∂g/∂w) + diag(∂g/∂w_k) @ D_k + diag(∂g/∂w_kk) @ D_kk
    """
    n_k = len(k_grid)
    N = len(w_flat)
    n_tau = N // n_k

    w_safe = np.clip(w_flat, 1e-12, None)
    wk_flat = D_k @ w_flat
    wkk_flat = D_kk @ w_flat

    k_col = np.repeat(k_grid, n_tau)   # shape (N,)

    A_val = 1.0 - k_col * wk_flat / (2.0 * w_safe)

    dg_dw   = A_val * k_col * wk_flat / w_safe**2 + wk_flat**2 / (4.0 * w_safe**2)
    dg_dwk  = -A_val * k_col / w_safe - wk_flat * (1.0 / w_safe + 0.25) / 2.0
    dg_dwkk = np.full(N, 0.5)

    A_bf = (sp.diags(dg_dw)
            + sp.diags(dg_dwk) @ D_k
            + sp.diags(dg_dwkk) @ D_kk)
    return A_bf


# ---------------------------------------------------------------------------
# M2 class
# ---------------------------------------------------------------------------

class M2TangentProjected(M1UnconstrainedKL):
    """KL simulation with each increment projected onto the linearised AF cone."""

    def __init__(self, k_grid, tau_grid, sobolev_matrix=None, q=5):
        super().__init__(k_grid, tau_grid, sobolev_matrix, q)

    # ------------------------------------------------------------------
    def project_step(self, w_current, hat_delta_flat, k_grid, tau_grid,
                     D_k, D_kk, D_tau, m_floor=1e-3, eps=1e-6):
        """Project a proposed increment onto the linearised AF cone.

        Solves:
            min   0.5 ||delta - hat_delta||^2
            s.t.  w + delta >= m_floor          (floor)
                  D_tau(w + delta) >= 0          (calendar)
                  g(w) + Dg[w](delta) >= eps     (butterfly)

        Parameters
        ----------
        w_current     : ndarray (n_k, n_tau)
        hat_delta_flat: ndarray (N,), proposed increment
        k_grid, tau_grid, D_k, D_kk, D_tau : grid & operators
        m_floor, eps  : constraint tolerances

        Returns
        -------
        ndarray (N,), projected increment
        """
        from src.surface.arbitrage_audit import compute_butterfly_margins

        n_k, n_tau = len(k_grid), len(tau_grid)
        N = n_k * n_tau
        w_flat = w_current.ravel()

        # --- RHS vectors ------------------------------------------------
        rhs_floor = m_floor - w_flat                       # delta >= rhs_floor

        wtau_flat = D_tau @ w_flat
        rhs_cal = -wtau_flat                               # D_tau @ delta >= rhs_cal

        wk   = (D_k  @ w_flat).reshape(n_k, n_tau)
        wkk  = (D_kk @ w_flat).reshape(n_k, n_tau)
        k_col = k_grid[:, np.newaxis]
        w_2d  = w_current.reshape(n_k, n_tau)
        g_grid = compute_butterfly_margins(w_2d, wk, wkk, k_grid)
        g_flat = g_grid.ravel()
        rhs_bf = eps - g_flat                              # A_bf @ delta >= rhs_bf

        A_bf = _build_butterfly_linear_matrix(w_flat, k_grid, D_k, D_kk)

        # --- CVXPY QP ---------------------------------------------------
        delta_var = cp.Variable(N)
        obj = cp.Minimize(0.5 * cp.sum_squares(delta_var - hat_delta_flat))
        D_tau_dense = np.asarray(D_tau.todense())
        A_bf_dense  = np.asarray(A_bf.todense())
        constraints = [
            delta_var          >= rhs_floor,
            D_tau_dense @ delta_var >= rhs_cal,
            A_bf_dense  @ delta_var >= rhs_bf,
        ]
        prob = cp.Problem(obj, constraints)
        try:
            prob.solve(solver=cp.CLARABEL, verbose=False)
        except Exception:
            try:
                prob.solve(solver=cp.SCS, verbose=False)
            except Exception:
                return hat_delta_flat.copy()

        if delta_var.value is None:
            return hat_delta_flat.copy()
        return delta_var.value

    # ------------------------------------------------------------------
    def generate_one_step(self, w_current, delta=1.0, n_scenarios=100, seed=None):
        """Generate n_scenarios projected one-step surfaces.

        Generates raw KL increments (as M1), then projects each through
        the linearised AF constraints at w_current.  Constraint matrices
        are computed once and reused across scenarios via parametric CVXPY.

        Parameters
        ----------
        w_current   : ndarray (n_k, n_tau)
        delta       : time-step scale
        n_scenarios : number of scenarios
        seed        : RNG seed

        Returns
        -------
        ndarray (n_scenarios, n_k, n_tau)
        """
        if self.eigvecs is None:
            raise RuntimeError("Call fit() before generate_one_step().")

        from src.surface.arbitrage_audit import compute_butterfly_margins
        from src.surface.grid import build_derivative_operators

        rng = np.random.default_rng(seed)
        k_grid, tau_grid = self.k_grid, self.tau_grid
        n_k, n_tau = len(k_grid), len(tau_grid)
        N = n_k * n_tau

        # Build derivative operators
        D_k, D_kk, D_tau = build_derivative_operators(k_grid, tau_grid)

        # --- Raw increments (M1) ----------------------------------------
        q = self.eigvecs.shape[1]
        stds = np.sqrt(delta * self.eigvals[:q])
        Z = rng.standard_normal((n_scenarios, q)) * stds[np.newaxis, :]
        raw_increments = Z @ self.eigvecs.T       # (n_scenarios, N)

        # --- Precompute constraint matrices (depend on w_current) --------
        w_flat = w_current.ravel()
        w_safe = np.clip(w_flat, 1e-12, None)

        rhs_floor = m_floor_val = 1e-3
        rhs_floor_vec = rhs_floor - w_flat

        wtau_flat = D_tau @ w_flat
        rhs_cal_vec = -wtau_flat

        wk   = (D_k  @ w_flat).reshape(n_k, n_tau)
        wkk  = (D_kk @ w_flat).reshape(n_k, n_tau)
        g_flat = compute_butterfly_margins(
            w_current.reshape(n_k, n_tau), wk, wkk, k_grid).ravel()

        A_bf = _build_butterfly_linear_matrix(w_flat, k_grid, D_k, D_kk)

        eps = 1e-6
        rhs_bf_vec = eps - g_flat

        D_tau_dense = np.asarray(D_tau.todense())
        A_bf_dense  = np.asarray(A_bf.todense())

        # --- Parametric CVXPY problem (compiled once) -------------------
        hat_p = cp.Parameter(N)
        delta_var = cp.Variable(N)
        obj = cp.Minimize(0.5 * cp.sum_squares(delta_var - hat_p))
        constraints = [
            delta_var          >= rhs_floor_vec,
            D_tau_dense @ delta_var >= rhs_cal_vec,
            A_bf_dense  @ delta_var >= rhs_bf_vec,
        ]
        prob = cp.Problem(obj, constraints)

        # Compile problem structure by solving once
        hat_p.value = raw_increments[0]
        try:
            prob.solve(solver=cp.CLARABEL, verbose=False)
        except Exception:
            pass

        # --- Solve for every scenario -----------------------------------
        out = np.empty((n_scenarios, N))
        for i in range(n_scenarios):
            hat_p.value = raw_increments[i]
            try:
                prob.solve(solver=cp.CLARABEL, verbose=False, warm_start=True)
            except Exception:
                out[i] = raw_increments[i]
                continue
            out[i] = delta_var.value if delta_var.value is not None else raw_increments[i]

        w_flat_bc = w_flat[np.newaxis, :]
        scenarios_flat = np.clip(w_flat_bc + out, 1e-8, None)
        return scenarios_flat.reshape(n_scenarios, n_k, n_tau)
