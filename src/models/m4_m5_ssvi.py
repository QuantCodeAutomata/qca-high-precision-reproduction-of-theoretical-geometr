"""Models M4 / M5: SSVI and ESSVI parametric surface dynamics.

M4SSVI   – fits standard SSVI per day (global rho, per-slice theta/phi),
            models parameter dynamics as AR(1), forecasts one step ahead.
M5ESSVI  – extends M4 with tau-dependent rho per slice.

H5 test  – Ljung-Box test on residuals of AR(1) dynamics to detect remaining
            serial correlation.
"""

import os
import sys
import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.linalg import eigh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

DEFAULT_K_GRID = np.linspace(-1.5, 0.5, 41)
DEFAULT_TAU_GRID = np.logspace(np.log10(7 / 365), np.log10(2.0), 21)


# ---------------------------------------------------------------------------
# SSVI core
# ---------------------------------------------------------------------------

def ssvi_surface(k, tau, theta_tau, rho, phi):
    """SSVI total-variance formula.

    w(k, tau) = theta_tau/2 * (1 + rho*phi*k + sqrt((phi*k + rho)^2 + 1 - rho^2))

    Parameters
    ----------
    k, tau    : float or array (broadcast-compatible)
    theta_tau : ATM total variance at maturity tau
    rho       : correlation in (-1, 1)
    phi       : skew parameter > 0

    Returns
    -------
    w : float or array
    """
    k = np.asarray(k, dtype=float)
    disc = np.sqrt((phi * k + rho) ** 2 + 1.0 - rho ** 2)
    return theta_tau / 2.0 * (1.0 + rho * phi * k + disc)


def check_ssvi_no_butterfly(theta, phi, rho):
    """Check Gatheral-Jacquier no-butterfly condition for SSVI.

    Sufficient conditions:
        (i)  theta * phi * (1 + |rho|) < 4
        (ii) theta * phi^2 * (1 + |rho|) <= 4

    Returns
    -------
    bool: True if both conditions hold.
    """
    abs_rho = abs(rho)
    cond1 = theta * phi  * (1.0 + abs_rho) < 4.0
    cond2 = theta * phi**2 * (1.0 + abs_rho) <= 4.0
    return bool(cond1 and cond2)


# ---------------------------------------------------------------------------
# Cross-section fitting
# ---------------------------------------------------------------------------

def fit_ssvi_crosssection(k_grid, w_obs, tau):
    """Fit SSVI parameters to a single tau cross-section.

    Parameters
    ----------
    k_grid : (n_k,) log-moneyness grid
    w_obs  : (n_k,) observed total-variance values
    tau    : float, maturity in years

    Returns
    -------
    dict with keys: theta, rho, phi, residuals, mse, no_butterfly
    """
    k_grid = np.asarray(k_grid)
    w_obs  = np.asarray(w_obs)

    atm_idx = np.argmin(np.abs(k_grid))
    theta0 = float(np.clip(w_obs[atm_idx], 1e-4, None))
    rho0   = -0.5
    phi0   = 1.0

    def objective(params):
        theta, rho_raw, phi = params
        rho = np.tanh(rho_raw)   # map R -> (-1, 1)
        w_fit = ssvi_surface(k_grid, tau, theta, rho, phi)
        return float(np.mean((w_fit - w_obs) ** 2))

    bounds = [(1e-5, None), (None, None), (1e-4, None)]
    x0 = [theta0, np.arctanh(np.clip(rho0, -0.999, 0.999)), phi0]

    result = minimize(objective, x0, method='L-BFGS-B', bounds=bounds,
                      options={'maxiter': 500, 'ftol': 1e-12})

    theta_fit = result.x[0]
    rho_fit   = float(np.tanh(result.x[1]))
    phi_fit   = result.x[2]

    w_fit = ssvi_surface(k_grid, tau, theta_fit, rho_fit, phi_fit)
    residuals = w_obs - w_fit

    return {
        'theta':        float(theta_fit),
        'rho':          float(rho_fit),
        'phi':          float(phi_fit),
        'residuals':    residuals,
        'mse':          float(np.mean(residuals ** 2)),
        'no_butterfly': check_ssvi_no_butterfly(theta_fit, phi_fit, rho_fit),
    }


# ---------------------------------------------------------------------------
# M4 SSVI
# ---------------------------------------------------------------------------

class M4SSVI:
    """SSVI model with per-slice (theta, rho, phi) and AR(1) parameter dynamics."""

    def __init__(self, k_grid, tau_grid):
        self.k_grid   = np.asarray(k_grid)
        self.tau_grid = np.asarray(tau_grid)
        # fitted
        self.param_series  = None   # (n_days, n_tau, 3) = [theta, rho, phi]
        self.ar_coefs      = None   # dict {p_name: (n_tau, 2)} = [a, b] for AR(1)
        self.ar_resid      = None   # (n_days-1, n_tau, 3) residuals from AR(1)

    # ------------------------------------------------------------------
    def fit_daily_params(self, surfaces, k_grid=None, tau_grid=None):
        """Fit SSVI params for every day and every tau slice.

        Parameters
        ----------
        surfaces : ndarray (n_days, n_k, n_tau)

        Returns
        -------
        self
        """
        if k_grid is None:
            k_grid = self.k_grid
        if tau_grid is None:
            tau_grid = self.tau_grid

        n_days, n_k, n_tau = surfaces.shape
        params = np.empty((n_days, n_tau, 3))    # [theta, rho, phi]

        for t in range(n_days):
            for j, tau in enumerate(tau_grid):
                res = fit_ssvi_crosssection(k_grid, surfaces[t, :, j], tau)
                params[t, j, 0] = res['theta']
                params[t, j, 1] = res['rho']
                params[t, j, 2] = res['phi']

        self.param_series = params
        return self

    # ------------------------------------------------------------------
    def fit_parameter_dynamics(self):
        """Fit AR(1) to each parameter-tau series.

        Returns
        -------
        self
        """
        if self.param_series is None:
            raise RuntimeError("Call fit_daily_params() first.")

        n_days, n_tau, n_p = self.param_series.shape
        names = ['theta', 'rho', 'phi']

        ar_coefs = {}
        ar_resid = np.empty((n_days - 1, n_tau, n_p))

        for p in range(n_p):
            coefs_p = np.empty((n_tau, 2))  # [a, b] for AR(1): y_t = a + b*y_{t-1}
            for j in range(n_tau):
                y = self.param_series[:, j, p]
                y_lag = y[:-1]
                y_cur = y[1:]
                # OLS: [a, b]
                X = np.column_stack([np.ones(len(y_lag)), y_lag])
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    coef, *_ = np.linalg.lstsq(X, y_cur, rcond=None)
                coefs_p[j] = coef
                ar_resid[:, j, p] = y_cur - X @ coef
            ar_coefs[names[p]] = coefs_p

        self.ar_coefs = ar_coefs
        self.ar_resid = ar_resid
        return self

    # ------------------------------------------------------------------
    def forecast_one_step(self, last_params=None):
        """Forecast SSVI params one step ahead using fitted AR(1).

        Parameters
        ----------
        last_params : ndarray (n_tau, 3) or None (uses last fitted day)

        Returns
        -------
        ndarray (n_tau, 3) forecast params [theta, rho, phi]
        """
        if self.ar_coefs is None:
            raise RuntimeError("Call fit_parameter_dynamics() first.")

        if last_params is None:
            last_params = self.param_series[-1]

        names = ['theta', 'rho', 'phi']
        n_tau = last_params.shape[0]
        forecast = np.empty((n_tau, 3))

        for p, name in enumerate(names):
            coefs = self.ar_coefs[name]   # (n_tau, 2)
            a = coefs[:, 0]
            b = coefs[:, 1]
            forecast[:, p] = a + b * last_params[:, p]

        # Clip to valid ranges
        forecast[:, 0] = np.clip(forecast[:, 0], 1e-5, None)  # theta > 0
        forecast[:, 1] = np.clip(forecast[:, 1], -0.999, 0.999)  # rho in (-1,1)
        forecast[:, 2] = np.clip(forecast[:, 2], 1e-4, None)  # phi > 0
        return forecast

    # ------------------------------------------------------------------
    def compute_residuals(self, surfaces):
        """Compute surface residuals: observed - SSVI_fit.

        Parameters
        ----------
        surfaces : ndarray (n_days, n_k, n_tau)

        Returns
        -------
        residuals : ndarray (n_days, n_k, n_tau)
        """
        if self.param_series is None:
            raise RuntimeError("Call fit_daily_params() first.")

        n_days, n_k, n_tau = surfaces.shape
        residuals = np.empty_like(surfaces)

        for t in range(n_days):
            for j, tau in enumerate(self.tau_grid):
                theta = self.param_series[t, j, 0]
                rho   = self.param_series[t, j, 1]
                phi   = self.param_series[t, j, 2]
                w_fit = ssvi_surface(self.k_grid, tau, theta, rho, phi)
                residuals[t, :, j] = surfaces[t, :, j] - w_fit

        return residuals


# ---------------------------------------------------------------------------
# M5 ESSVI  (tau-dependent rho – same fitting path, no shared-rho constraint)
# ---------------------------------------------------------------------------

class M5ESSVI(M4SSVI):
    """Extended SSVI: per-slice independent rho(tau).

    The fitting is identical to M4 (`fit_ssvi_crosssection` already fits rho
    per slice).  The dynamics and residual methods are inherited from M4.
    """

    def __init__(self, k_grid, tau_grid):
        super().__init__(k_grid, tau_grid)


# ---------------------------------------------------------------------------
# H5 hypothesis test: residual autocorrelation
# ---------------------------------------------------------------------------

def test_h5_residual_autocorrelation(residuals_flat, lags=5, alpha=0.05):
    """Test H5: AR(1) residuals are white noise (no serial correlation).

    Uses the Ljung-Box test from statsmodels on the flattened residual series.

    Parameters
    ----------
    residuals_flat : 1-D array of residuals
    lags           : maximum lag to test
    alpha          : significance level

    Returns
    -------
    (any_significant, lb_stats, lb_pvals)
        any_significant : bool, True if ANY lag rejects H0 at level alpha
        lb_stats        : ndarray of LB statistics for each lag
        lb_pvals        : ndarray of p-values for each lag
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox

    residuals_flat = np.asarray(residuals_flat, dtype=float)
    # Drop NaNs
    residuals_flat = residuals_flat[np.isfinite(residuals_flat)]

    result = acorr_ljungbox(residuals_flat, lags=lags, return_df=True)
    lb_stats = result['lb_stat'].to_numpy()
    lb_pvals = result['lb_pvalue'].to_numpy()
    any_significant = bool(np.any(lb_pvals < alpha))

    return any_significant, lb_stats, lb_pvals
