"""Model M1: Unconstrained Karhunen-Loève simulation of surface increments.

Fits q leading KL modes from the empirical covariance of daily increments and
generates unconstrained one-step scenarios by sampling Gaussian scores.
"""

import os
import sys

import numpy as np
from scipy.linalg import eigh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

DEFAULT_K_GRID = np.linspace(-1.5, 0.5, 41)
DEFAULT_TAU_GRID = np.logspace(np.log10(7 / 365), np.log10(2.0), 21)


class M1UnconstrainedKL:
    """Unconstrained KL model: sample increments in the leading eigendirections."""

    def __init__(self, k_grid, tau_grid, sobolev_matrix=None, q=5):
        self.k_grid = np.asarray(k_grid)
        self.tau_grid = np.asarray(tau_grid)
        self.sobolev_matrix = sobolev_matrix
        self.q = q
        # fitted
        self.eigvals = None   # (q,)
        self.eigvecs = None   # (N, q)
        self.mean_increment = None  # (N,)

    # ------------------------------------------------------------------
    def fit(self, surfaces_train):
        """Fit KL modes from training surfaces.

        Parameters
        ----------
        surfaces_train : ndarray (n_days, n_k, n_tau)
        """
        n_days, n_k, n_tau = surfaces_train.shape
        N = n_k * n_tau
        flat = surfaces_train.reshape(n_days, N)
        increments = np.diff(flat, axis=0)           # (n_days-1, N)
        n_obs = increments.shape[0]

        self.mean_increment = increments.mean(axis=0)
        centered = increments - self.mean_increment

        cov = (centered.T @ centered) / max(n_obs - 1, 1)  # (N, N)

        q_actual = min(self.q, N, n_obs - 1)
        idx_range = [N - q_actual, N - 1]

        if self.sobolev_matrix is not None:
            vals, vecs = eigh(cov, self.sobolev_matrix, subset_by_index=idx_range)
        else:
            vals, vecs = eigh(cov, subset_by_index=idx_range)

        # flip to descending order
        self.eigvals = np.clip(vals[::-1].copy(), 0.0, None)
        self.eigvecs = vecs[:, ::-1].copy()   # (N, q_actual)
        return self

    # ------------------------------------------------------------------
    def generate_one_step(self, w_current, delta=1.0, n_scenarios=100, seed=None):
        """Generate n_scenarios one-step total-variance surfaces.

        Parameters
        ----------
        w_current   : ndarray (n_k, n_tau), current surface.
        delta       : time step scaling (default 1.0 = one day).
        n_scenarios : number of Monte-Carlo paths.
        seed        : optional RNG seed.

        Returns
        -------
        ndarray (n_scenarios, n_k, n_tau)
        """
        if self.eigvecs is None:
            raise RuntimeError("Call fit() before generate_one_step().")

        rng = np.random.default_rng(seed)
        n_k, n_tau = len(self.k_grid), len(self.tau_grid)
        q = self.eigvecs.shape[1]

        stds = np.sqrt(delta * self.eigvals[:q])
        Z = rng.standard_normal((n_scenarios, q)) * stds[np.newaxis, :]
        increments = Z @ self.eigvecs.T               # (n_scenarios, N)

        w_flat = w_current.ravel()
        scenarios_flat = w_flat[np.newaxis, :] + increments
        scenarios_flat = np.clip(scenarios_flat, 1e-8, None)
        return scenarios_flat.reshape(n_scenarios, n_k, n_tau)

    # ------------------------------------------------------------------
    def compute_violation_stats(self, scenarios, k_grid, tau_grid, D_k, D_kk, D_tau,
                                m_floor=1e-3):
        """Compute butterfly/calendar/floor violation rates over a scenario set.

        Parameters
        ----------
        scenarios : ndarray (n_scenarios, n_k, n_tau)
        k_grid, tau_grid : grids
        D_k, D_kk, D_tau : sparse derivative operators
        m_floor   : floor level for total variance

        Returns
        -------
        dict with keys butterfly_violation_rate, calendar_violation_rate,
             floor_violation_rate, and raw counts.
        """
        from src.surface.arbitrage_audit import (
            compute_butterfly_margins, compute_calendar_margins, compute_floor_margins,
        )
        n_scenarios, n_k, n_tau = scenarios.shape
        N = n_k * n_tau

        bf_viols = 0
        cal_viols = 0
        flr_viols = 0

        for s in range(n_scenarios):
            w = scenarios[s]
            w_flat = w.ravel()
            wk = (D_k @ w_flat).reshape(n_k, n_tau)
            wkk = (D_kk @ w_flat).reshape(n_k, n_tau)
            wtau = (D_tau @ w_flat).reshape(n_k, n_tau)

            bf_viols  += int(np.sum(compute_butterfly_margins(w, wk, wkk, k_grid) < 0))
            cal_viols += int(np.sum(compute_calendar_margins(w, wtau) < 0))
            flr_viols += int(np.sum(compute_floor_margins(w, m_floor) < 0))

        total = n_scenarios * N
        return {
            'butterfly_violation_rate': bf_viols  / total,
            'calendar_violation_rate':  cal_viols / total,
            'floor_violation_rate':     flr_viols / total,
            'butterfly_violations': bf_viols,
            'calendar_violations':  cal_viols,
            'floor_violations':     flr_viols,
            'total_points':  total,
            'n_scenarios':   n_scenarios,
        }
