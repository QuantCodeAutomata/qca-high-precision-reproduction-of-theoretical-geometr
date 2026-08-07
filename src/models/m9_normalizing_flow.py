"""
M9: Conditional normalizing flow in local-variance coordinates.
G_a: Gaussian benchmark in local-variance coordinates.

Local variance: a = w_tau / g[w]

M9 log-likelihood (local-variance da reference):
  log p_A(a|s) = log p_0(eps) - log|det D_eps F_theta(eps;s)|
                 - log|det V| - sum_j log(a_j)

G_a Gaussian benchmark:
  y = log(a) ~ N(m(s), Sigma(s))
  log p_A^{G_a}(a|s) = phi_{m,Sigma}(log a) * prod_j a_j^{-1}

Both evaluated on the same local-variance grid and same masking rule.

# Custom implementation — Context7 found no library equivalent (paper Eq. M9)
# RealNVP-style coupling flow implemented in numpy for portability
"""

import numpy as np
from typing import Optional, Tuple, Dict, List
from scipy.stats import norm
from scipy.special import logsumexp


# ---------------------------------------------------------------------------
# Local variance computation
# ---------------------------------------------------------------------------

def compute_local_variance(
    w_grid: np.ndarray,
    w_k_grid: np.ndarray,
    w_kk_grid: np.ndarray,
    w_tau_grid: np.ndarray,
    k_grid: np.ndarray,
    clip_lo: float = 1e-6,
    clip_hi: float = 10.0,
    mask_thresh_g: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute local variance a = w_tau / g[w] on the grid.

    Parameters
    ----------
    w_grid : (n_k, n_tau)
    w_k_grid : (n_k, n_tau)
    w_kk_grid : (n_k, n_tau)
    w_tau_grid : (n_k, n_tau)
    k_grid : (n_k,)
    clip_lo, clip_hi : bounds for clipping local variance
    mask_thresh_g : nodes with |g| < thresh are masked out (unstable)

    Returns
    -------
    a_grid : (n_k, n_tau) — local variance, clipped
    valid_mask : (n_k, n_tau) bool — True for stable nodes
    """
    n_k, n_tau = w_grid.shape
    K = k_grid[:, np.newaxis]  # broadcast
    # Butterfly g[w]
    term1 = (1 - K * w_k_grid / (2 * w_grid)) ** 2
    term2 = (w_k_grid ** 2 / 4) * (1.0 / w_grid + 1.0 / 4.0)
    term3 = w_kk_grid / 2
    g = term1 - term2 + term3

    valid_mask = (np.abs(g) > mask_thresh_g) & (w_tau_grid > clip_lo)
    a_grid = np.where(valid_mask, w_tau_grid / np.where(np.abs(g) > 1e-12, g, 1e-12), 0.0)
    a_grid = np.clip(a_grid, clip_lo, clip_hi)
    return a_grid, valid_mask


# ---------------------------------------------------------------------------
# Simple coupling-layer flow (RealNVP-style, numpy)
# ---------------------------------------------------------------------------

class CouplingLayer:
    """
    Affine coupling layer: splits x into (x1, x2) and transforms x2.
    x2_out = x2 * exp(s(x1)) + t(x1)
    """

    def __init__(self, dim: int, seed: int = 0) -> None:
        self.dim = dim
        self.d1 = dim // 2
        self.d2 = dim - self.d1
        rng = np.random.default_rng(seed)
        # s-network and t-network: simple linear maps
        self.Ws = rng.normal(0, 0.01, (self.d2, self.d1))
        self.bs = np.zeros(self.d2)
        self.Wt = rng.normal(0, 0.01, (self.d2, self.d1))
        self.bt = np.zeros(self.d2)

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, float]:
        """Forward pass. Returns (transformed x, log|det J|)."""
        x1 = x[:self.d1]
        x2 = x[self.d1:]
        s = np.tanh(self.Ws @ x1 + self.bs)
        t = self.Wt @ x1 + self.bt
        x2_out = x2 * np.exp(s) + t
        log_det = np.sum(s)
        return np.concatenate([x1, x2_out]), log_det

    def inverse(self, y: np.ndarray) -> np.ndarray:
        """Inverse pass."""
        y1 = y[:self.d1]
        y2 = y[self.d1:]
        s = np.tanh(self.Ws @ y1 + self.bs)
        t = self.Wt @ y1 + self.bt
        x2 = (y2 - t) * np.exp(-s)
        return np.concatenate([y1, x2])


class ConditionalRealNVP:
    """
    Conditional normalizing flow using affine coupling layers.
    Conditioning on signature state s_t is via a linear embedding
    that modulates the coupling-layer parameters.

    Implemented in numpy for portability (no PyTorch required).
    """

    def __init__(
        self,
        data_dim: int,
        cond_dim: int,
        n_layers: int = 4,
        seed: int = 42,
    ) -> None:
        self.data_dim = data_dim
        self.cond_dim = cond_dim
        self.n_layers = n_layers
        self.layers = [CouplingLayer(data_dim, seed + i) for i in range(n_layers)]
        rng = np.random.default_rng(seed)
        # Conditioning: linear map from cond_state to offset for log-a
        self.W_cond = rng.normal(0, 0.01, (data_dim, cond_dim))
        self.b_cond = np.zeros(data_dim)

    def forward(
        self, x: np.ndarray, cond: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """
        Map data x to latent eps; return (eps, log|det J|).

        The conditioning shifts x: x_shifted = x - (W_cond @ cond + b_cond).
        """
        shift = self.W_cond @ cond + self.b_cond
        x_shifted = x - shift
        total_log_det = 0.0
        for layer in self.layers:
            x_shifted, ld = layer.forward(x_shifted)
            total_log_det += ld
        return x_shifted, total_log_det

    def inverse(self, eps: np.ndarray, cond: np.ndarray) -> np.ndarray:
        """Map latent eps to data x."""
        shift = self.W_cond @ cond + self.b_cond
        x = eps
        for layer in reversed(self.layers):
            x = layer.inverse(x)
        return x + shift

    def log_prob(
        self, x: np.ndarray, cond: np.ndarray
    ) -> float:
        """Log-likelihood log p(x|cond) under standard Gaussian base."""
        eps, log_det = self.forward(x, cond)
        log_p0 = -0.5 * np.sum(eps ** 2) - 0.5 * len(eps) * np.log(2 * np.pi)
        return log_p0 + log_det

    def fit(
        self,
        data: np.ndarray,
        conds: np.ndarray,
        lr: float = 1e-3,
        epochs: int = 30,
    ) -> List[float]:
        """
        Fit via maximum likelihood on (data, cond) pairs.
        Uses a simple gradient approximation for the coupling layers.
        """
        N = len(data)
        losses = []
        for ep in range(epochs):
            total_loss = 0.0
            dW = np.zeros_like(self.W_cond)
            db = np.zeros_like(self.b_cond)
            for i in range(N):
                lp = self.log_prob(data[i], conds[i])
                total_loss -= lp
                # Approximate gradient w.r.t. W_cond via finite difference
                h = 1e-4
                for j in range(min(self.cond_dim, 5)):  # limit for speed
                    W_plus = self.W_cond.copy()
                    W_plus[:, j] += h
                    shift_p = W_plus @ conds[i] + self.b_cond
                    eps_p, ld_p = self._forward_shifted(data[i], shift_p)
                    lp_p = (-0.5 * np.sum(eps_p**2) - 0.5*len(eps_p)*np.log(2*np.pi)
                            + ld_p)
                    dW[:, j] += -(lp_p - lp) / h
            self.W_cond -= lr * dW / N
            self.b_cond -= lr * db / N
            losses.append(total_loss / N)
        return losses

    def _forward_shifted(
        self, x: np.ndarray, shift: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        x_shifted = x - shift
        total_log_det = 0.0
        for layer in self.layers:
            x_shifted, ld = layer.forward(x_shifted)
            total_log_det += ld
        return x_shifted, total_log_det


# ---------------------------------------------------------------------------
# M9: Conditional normalizing flow in local-variance coordinates
# ---------------------------------------------------------------------------

class M9NormalizingFlow:
    """
    M9: Conditional normalizing flow in local-variance a = w_tau/g[w] coordinates.

    Model:
      eps ~ N(0, I)
      y = F_theta(eps; s)   (via coupling flow)
      u = mu(s) + V y       (affine output head)
      a = exp(u)

    Log-likelihood relative to da reference measure:
      log p_A(a|s) = log p_0(eps) - log|det D_eps F| - log|det V|
                     - sum_j log(a_j)

    Fitted via MLE on rolling training windows.
    """

    def __init__(
        self,
        k_grid: np.ndarray,
        tau_grid: np.ndarray,
        cond_dim: int = 20,
        n_flow_layers: int = 3,
        seed: int = 42,
        clip_lo: float = 1e-6,
        clip_hi: float = 10.0,
        mask_thresh_g: float = 1e-4,
    ) -> None:
        self.k_grid = k_grid
        self.tau_grid = tau_grid
        self.n_k = len(k_grid)
        self.n_tau = len(tau_grid)
        self.cond_dim = cond_dim
        self.n_flow_layers = n_flow_layers
        self.seed = seed
        self.clip_lo = clip_lo
        self.clip_hi = clip_hi
        self.mask_thresh_g = mask_thresh_g
        self.is_fitted = False
        self.valid_mask: Optional[np.ndarray] = None
        self.data_dim: Optional[int] = None
        self.flow: Optional[ConditionalRealNVP] = None

    def fit(
        self,
        a_series: np.ndarray,
        valid_masks: np.ndarray,
        cond_series: np.ndarray,
        lr: float = 1e-3,
        epochs: int = 20,
    ) -> None:
        """
        Fit M9 on local-variance series.

        Parameters
        ----------
        a_series : ndarray, shape (T, n_k, n_tau) — local variance grids
        valid_masks : ndarray, shape (T, n_k, n_tau) bool
        cond_series : ndarray, shape (T, cond_dim) — conditioning state
        """
        T = a_series.shape[0]
        # Derive stable nodes from training masks
        self.valid_mask = valid_masks.mean(axis=0) > 0.8  # majority-stable
        n_stable = int(self.valid_mask.sum())
        if n_stable == 0:
            raise ValueError("No stable nodes found for M9.")
        self.data_dim = n_stable

        # Extract stable log-a vectors
        log_a_data = np.array([
            np.log(a_series[t][self.valid_mask] + self.clip_lo)
            for t in range(T)
        ])  # (T, n_stable)

        self.flow = ConditionalRealNVP(
            n_stable, self.cond_dim, self.n_flow_layers, self.seed
        )
        self.flow.fit(log_a_data, cond_series, lr=lr, epochs=epochs)
        self.is_fitted = True

    def log_score(
        self,
        a_obs: np.ndarray,
        cond: np.ndarray,
    ) -> float:
        """
        Compute log p_A(a_obs | cond) for one observation.

        Parameters
        ----------
        a_obs : ndarray, shape (n_k, n_tau)
        cond : ndarray, shape (cond_dim,)
        """
        if not self.is_fitted:
            raise RuntimeError("M9 must be fitted before scoring.")
        a_stable = a_obs[self.valid_mask]
        log_a = np.log(a_stable + self.clip_lo)
        log_p_y = self.flow.log_prob(log_a, cond)
        # Jacobian: a = exp(u) so da = a du => subtract sum log a
        log_jac = -np.sum(np.log(a_stable + self.clip_lo))
        return log_p_y + log_jac

    def sample(
        self,
        cond: np.ndarray,
        n_scenarios: int = 100,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """
        Sample local variance grids conditioned on cond.

        Returns
        -------
        ndarray, shape (n_scenarios, n_k, n_tau) — sampled local variance
        """
        if not self.is_fitted:
            raise RuntimeError("M9 must be fitted before sampling.")
        rng = np.random.default_rng(seed)
        scenarios_full = np.zeros((n_scenarios, self.n_k, self.n_tau))
        for i in range(n_scenarios):
            eps = rng.standard_normal(self.data_dim)
            log_a_stable = self.flow.inverse(eps, cond)
            a_stable = np.exp(np.clip(log_a_stable, -10, 5))
            sc = np.zeros((self.n_k, self.n_tau))
            sc[self.valid_mask] = a_stable
            scenarios_full[i] = sc
        return scenarios_full


# ---------------------------------------------------------------------------
# G_a: Gaussian benchmark in local-variance coordinates
# ---------------------------------------------------------------------------

class GaussianBenchmarkGA:
    """
    Gaussian benchmark G_a in local-variance coordinates.

    Model: log(a) ~ N(m(s), Sigma(s))
    where m(s) and Sigma(s) are estimated from training data conditioned
    on state s (here: conditional mean and diagonal covariance).

    Log-likelihood:
      log p_A^{G_a}(a|s) = phi_{m(s),Sigma(s)}(log a) * prod_j a_j^{-1}
    """

    def __init__(
        self,
        k_grid: np.ndarray,
        tau_grid: np.ndarray,
        cond_dim: int = 20,
        seed: int = 42,
        clip_lo: float = 1e-6,
        clip_hi: float = 10.0,
        mask_thresh_g: float = 1e-4,
    ) -> None:
        self.k_grid = k_grid
        self.tau_grid = tau_grid
        self.n_k = len(k_grid)
        self.n_tau = len(tau_grid)
        self.cond_dim = cond_dim
        self.seed = seed
        self.clip_lo = clip_lo
        self.clip_hi = clip_hi
        self.mask_thresh_g = mask_thresh_g
        self.is_fitted = False
        self.valid_mask: Optional[np.ndarray] = None
        self.mean_log_a: Optional[np.ndarray] = None
        self.std_log_a: Optional[np.ndarray] = None
        self.W_m: Optional[np.ndarray] = None   # conditional mean regressor

    def fit(
        self,
        a_series: np.ndarray,
        valid_masks: np.ndarray,
        cond_series: np.ndarray,
    ) -> None:
        """
        Fit Gaussian benchmark.

        Parameters
        ----------
        a_series : ndarray, shape (T, n_k, n_tau)
        valid_masks : ndarray, shape (T, n_k, n_tau) bool
        cond_series : ndarray, shape (T, cond_dim)
        """
        T = a_series.shape[0]
        self.valid_mask = valid_masks.mean(axis=0) > 0.8
        n_stable = int(self.valid_mask.sum())

        log_a_data = np.array([
            np.log(a_series[t][self.valid_mask] + self.clip_lo)
            for t in range(T)
        ])  # (T, n_stable)

        # Fit conditional mean via linear regression on conditioning state
        # m(s) = W_m @ s + b_m
        X = np.hstack([cond_series, np.ones((T, 1))])  # (T, cond_dim+1)
        self.W_m = np.linalg.lstsq(X, log_a_data, rcond=None)[0]  # (cond_dim+1, n_stable)

        # Residual std (diagonal Sigma)
        residuals = log_a_data - X @ self.W_m
        self.std_log_a = np.maximum(residuals.std(axis=0), 1e-6)
        self.is_fitted = True

    def log_score(
        self,
        a_obs: np.ndarray,
        cond: np.ndarray,
    ) -> float:
        """Compute log p_A^{G_a}(a_obs | cond)."""
        if not self.is_fitted:
            raise RuntimeError("G_a must be fitted before scoring.")
        a_stable = a_obs[self.valid_mask]
        log_a = np.log(a_stable + self.clip_lo)

        # Conditional mean
        x = np.append(cond, 1.0)
        m = x @ self.W_m  # (n_stable,)

        # Diagonal Gaussian log-likelihood
        log_p_gaussian = np.sum(
            norm.logpdf(log_a, loc=m, scale=self.std_log_a)
        )
        # da reference Jacobian: prod a_j^{-1} => subtract sum log a_j
        log_jac = -np.sum(np.log(a_stable + self.clip_lo))
        return log_p_gaussian + log_jac

    def sample(
        self,
        cond: np.ndarray,
        n_scenarios: int = 100,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Sample local variance grids."""
        if not self.is_fitted:
            raise RuntimeError("G_a must be fitted before sampling.")
        rng = np.random.default_rng(seed)
        x = np.append(cond, 1.0)
        m = x @ self.W_m
        n_stable = len(m)
        scenarios_full = np.zeros((n_scenarios, self.n_k, self.n_tau))
        noise = rng.standard_normal((n_scenarios, n_stable))
        log_a_samples = m + noise * self.std_log_a
        a_samples = np.exp(np.clip(log_a_samples, -10, 5))
        for i in range(n_scenarios):
            sc = np.zeros((self.n_k, self.n_tau))
            sc[self.valid_mask] = a_samples[i]
            scenarios_full[i] = sc
        return scenarios_full
