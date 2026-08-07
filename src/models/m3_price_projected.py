"""Model M3: Price-space projected KL simulation.

Generates increments in total-variance space (KL), converts to call-price
space, then projects onto the admissible price set defined by:
  • floor / ceiling bounds on call prices
  • calendar-spread monotonicity in tau
  • butterfly convexity in k

The projection is a CVXPY QP:
    min  0.5 ||c - c_in||^2
    s.t. price_lo <= c <= price_hi
         D_tau_mat @ c >= 0
         L_k_mat   @ c >= 0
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
# Price constraint matrices
# ---------------------------------------------------------------------------

def build_price_constraint_matrices(k_grid, tau_grid, m_floor=1e-3, M_bar=4.0):
    """Build linear constraint matrices for the admissible call-price set.

    Parameters
    ----------
    k_grid, tau_grid : 1-D arrays
    m_floor   : lower bound on total variance (translates to a call-price floor)
    M_bar     : upper bound on call price (normalised; ≤ 1 for forward-normalised)

    Returns
    -------
    (price_lo, price_hi, D_tau_mat, L_k_mat)
        price_lo  : ndarray (N,) lower bound on each call-price node
        price_hi  : ndarray (N,) upper bound
        D_tau_mat : sparse (n_constraints_cal, N) calendar constraint A s.t. A c >= 0
        L_k_mat   : sparse (n_constraints_bf,  N) convexity constraint A s.t. A c >= 0
    """
    from src.surface.bs_inversion import bs_call_price

    n_k, n_tau = len(k_grid), len(tau_grid)
    N = n_k * n_tau

    # Floor: c >= BS(k, m_floor) (intrinsic + small total-variance floor)
    price_lo = np.empty(N)
    for i, k in enumerate(k_grid):
        c_floor = bs_call_price(k, m_floor)
        intrinsic = max(1.0 - np.exp(k), 0.0)
        price_lo[i * n_tau:(i + 1) * n_tau] = max(c_floor, intrinsic + 1e-8)

    # Ceiling: c <= min(1, M_bar) (cannot exceed forward price)
    price_hi = np.full(N, min(1.0, M_bar))

    # Calendar constraint: c(k, tau_{j+1}) >= c(k, tau_j)
    # For each k-row, build n_tau-1 difference constraints
    rows_cal, cols_cal_hi, cols_cal_lo = [], [], []
    row_idx = 0
    for i in range(n_k):
        for j in range(n_tau - 1):
            idx_lo = i * n_tau + j
            idx_hi = i * n_tau + j + 1
            rows_cal += [row_idx, row_idx]
            cols_cal_hi.append(idx_hi)
            cols_cal_lo.append(idx_lo)
            row_idx += 1
    n_cal = row_idx
    data_cal = np.array([1.0] * n_cal + [-1.0] * n_cal)
    rows_data = list(range(n_cal)) + list(range(n_cal))
    cols_data = cols_cal_hi + cols_cal_lo
    D_tau_mat = sp.csr_matrix((data_cal, (rows_data, cols_data)), shape=(n_cal, N))

    # Butterfly convexity: second difference >= 0
    # c(k_{i-1}, j) - 2*c(k_i, j) + c(k_{i+1}, j) >= 0
    rows_bf, cols_bf, vals_bf = [], [], []
    row_idx = 0
    for j in range(n_tau):
        for i in range(1, n_k - 1):
            h_b = k_grid[i] - k_grid[i - 1]
            h_f = k_grid[i + 1] - k_grid[i]
            idx_l = (i - 1) * n_tau + j
            idx_c = i * n_tau + j
            idx_r = (i + 1) * n_tau + j
            rows_bf  += [row_idx, row_idx, row_idx]
            cols_bf  += [idx_l, idx_c, idx_r]
            vals_bf  += [1.0 / h_b, -(1.0 / h_b + 1.0 / h_f), 1.0 / h_f]
            row_idx  += 1
    n_bf = row_idx
    L_k_mat = sp.csr_matrix((vals_bf, (rows_bf, cols_bf)), shape=(n_bf, N))

    return price_lo, price_hi, D_tau_mat, L_k_mat


# ---------------------------------------------------------------------------
# Price-space projection
# ---------------------------------------------------------------------------

def project_to_admissible_price_set(c_vec, price_lo, price_hi, D_tau_mat, L_k_mat):
    """Project c_vec onto the admissible call-price set via CVXPY QP.

    min  0.5 ||c - c_vec||^2
    s.t. price_lo <= c <= price_hi
         D_tau_mat @ c >= 0
         L_k_mat   @ c >= 0

    Returns
    -------
    ndarray (N,), projected call prices.
    """
    N = len(c_vec)
    c_var = cp.Variable(N)
    obj = cp.Minimize(0.5 * cp.sum_squares(c_var - c_vec))
    constraints = [
        c_var >= price_lo,
        c_var <= price_hi,
        D_tau_mat @ c_var >= 0,
        L_k_mat   @ c_var >= 0,
    ]
    prob = cp.Problem(obj, constraints)
    try:
        prob.solve(solver=cp.CLARABEL, verbose=False)
    except Exception:
        try:
            prob.solve(solver=cp.SCS, verbose=False)
        except Exception:
            return np.clip(c_vec, price_lo, price_hi)

    if c_var.value is None:
        return np.clip(c_vec, price_lo, price_hi)
    return c_var.value


# ---------------------------------------------------------------------------
# M3 class
# ---------------------------------------------------------------------------

class M3PriceProjected(M1UnconstrainedKL):
    """KL simulation followed by projection in call-price space.

    Scenarios are generated by:
    1. Sampling KL increments in TV space.
    2. Converting to call prices.
    3. Projecting onto the admissible price set (floor, ceiling, calendar, butterfly).
    4. Converting back to TV space.

    The CVXPY projection problem is precompiled in ``fit()`` and reused across
    scenarios via parameter substitution for speed.
    """

    def __init__(self, k_grid, tau_grid, sobolev_matrix=None, q=5,
                 m_floor=1e-3, M_bar=4.0):
        super().__init__(k_grid, tau_grid, sobolev_matrix, q)
        self.m_floor = m_floor
        self.M_bar   = M_bar
        # Built in fit()
        self._price_lo   = None
        self._price_hi   = None
        self._D_tau_mat  = None
        self._L_k_mat    = None
        self._cvxpy_prob = None
        self._cvxpy_cin  = None
        self._cvxpy_cvar = None

    # ------------------------------------------------------------------
    def fit(self, surfaces_train):
        super().fit(surfaces_train)
        self._price_lo, self._price_hi, self._D_tau_mat, self._L_k_mat = \
            build_price_constraint_matrices(
                self.k_grid, self.tau_grid, self.m_floor, self.M_bar)
        self._compile_projection()
        return self

    # ------------------------------------------------------------------
    def _compile_projection(self):
        """Precompile the CVXPY projection problem (called once in fit)."""
        N = len(self.k_grid) * len(self.tau_grid)
        c_in  = cp.Parameter(N)
        c_var = cp.Variable(N)
        obj   = cp.Minimize(0.5 * cp.sum_squares(c_var - c_in))
        constraints = [
            c_var >= self._price_lo,
            c_var <= self._price_hi,
            self._D_tau_mat @ c_var >= 0,
            self._L_k_mat   @ c_var >= 0,
        ]
        prob = cp.Problem(obj, constraints)
        # Warm-start compile with a feasible point
        c_in.value = (self._price_lo + self._price_hi) / 2
        try:
            prob.solve(solver=cp.CLARABEL, verbose=False)
        except Exception:
            pass
        self._cvxpy_prob = prob
        self._cvxpy_cin  = c_in
        self._cvxpy_cvar = c_var

    # ------------------------------------------------------------------
    def to_total_variance(self, c_grid):
        """Convert call-price grid to total-variance grid."""
        from src.surface.bs_inversion import surface_price_to_var
        return surface_price_to_var(c_grid, self.k_grid)

    # ------------------------------------------------------------------
    def _project_price(self, c_flat):
        """Project a flat call-price vector using the precompiled CVXPY problem."""
        if self._cvxpy_prob is None:
            return project_to_admissible_price_set(
                c_flat, self._price_lo, self._price_hi,
                self._D_tau_mat, self._L_k_mat)
        self._cvxpy_cin.value = c_flat
        try:
            self._cvxpy_prob.solve(solver=cp.CLARABEL, verbose=False, warm_start=True)
        except Exception:
            try:
                self._cvxpy_prob.solve(solver=cp.SCS, verbose=False)
            except Exception:
                return np.clip(c_flat, self._price_lo, self._price_hi)
        val = self._cvxpy_cvar.value
        return val if val is not None else np.clip(c_flat, self._price_lo, self._price_hi)

    # ------------------------------------------------------------------
    def generate_one_step(self, w_current, delta=1.0, n_scenarios=100, seed=None):
        """Generate scenarios in total-variance space via price projection."""
        from src.surface.bs_inversion import surface_var_to_price, surface_price_to_var

        if self.eigvecs is None:
            raise RuntimeError("Call fit() before generate_one_step().")

        rng = np.random.default_rng(seed)
        n_k, n_tau = len(self.k_grid), len(self.tau_grid)
        N = n_k * n_tau

        q = self.eigvecs.shape[1]
        stds = np.sqrt(delta * self.eigvals[:q])
        Z = rng.standard_normal((n_scenarios, q)) * stds[np.newaxis, :]
        raw_increments = Z @ self.eigvecs.T      # (n_scenarios, N)

        w_flat = w_current.ravel()
        out_w   = np.empty((n_scenarios, n_k, n_tau))
        out_c   = np.empty((n_scenarios, N))       # price scenarios for feasibility check

        for i in range(n_scenarios):
            w_new = np.clip(w_flat + raw_increments[i], 1e-8, None).reshape(n_k, n_tau)
            c_new = surface_var_to_price(w_new, self.k_grid).ravel()
            c_proj = self._project_price(c_new)
            out_c[i] = c_proj
            try:
                out_w[i] = surface_price_to_var(c_proj.reshape(n_k, n_tau), self.k_grid)
            except Exception:
                out_w[i] = w_new

        self._last_price_scenarios = out_c   # stored for price-space feasibility check
        return out_w

    # ------------------------------------------------------------------
    def check_price_feasibility(self, c_scenarios):
        """Count infeasible price scenarios and per-constraint violation rates.

        Parameters
        ----------
        c_scenarios : ndarray (n_scenarios, N), projected call prices

        Returns
        -------
        dict with feasibility statistics in price space.
        """
        n_scen, N = c_scenarios.shape
        floor_viols   = int(np.sum(c_scenarios < self._price_lo[np.newaxis, :] - 1e-5))
        ceil_viols    = int(np.sum(c_scenarios > self._price_hi[np.newaxis, :] + 1e-5))
        cal_viols     = int(np.sum(
            (self._D_tau_mat @ c_scenarios.T).T < -1e-5))
        bf_viols      = int(np.sum(
            (self._L_k_mat   @ c_scenarios.T).T < -1e-5))
        total = n_scen * N
        infeasible_scen = int(np.sum(
            np.any(c_scenarios < self._price_lo[np.newaxis, :] - 1e-5, axis=1) |
            np.any(c_scenarios > self._price_hi[np.newaxis, :] + 1e-5, axis=1) |
            np.any((self._D_tau_mat @ c_scenarios.T).T < -1e-5, axis=1) |
            np.any((self._L_k_mat   @ c_scenarios.T).T < -1e-5, axis=1)
        ))
        return {
            'infeasible_scenarios':  infeasible_scen,
            'floor_violation_rate':  floor_viols  / total,
            'ceiling_violation_rate':ceil_viols   / total,
            'calendar_violation_rate': cal_viols  / total,
            'butterfly_violation_rate': bf_viols  / total,
            'n_scenarios': n_scen,
        }

    # ------------------------------------------------------------------
    def compute_violation_stats(self, scenarios, k_grid, tau_grid, D_k, D_kk, D_tau,
                                m_floor=1e-3):
        """Delegate to M1's violation stats (TV-space, for cross-model comparison)."""
        return M1UnconstrainedKL.compute_violation_stats(
            self, scenarios, k_grid, tau_grid, D_k, D_kk, D_tau, m_floor)
