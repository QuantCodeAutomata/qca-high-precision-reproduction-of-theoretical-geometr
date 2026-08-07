"""
M8: Path-memory feasible price-surface generator via fading signatures.

Fading signatures are computed via the triangular dynamics:
  dS_t^{lambda,i1...im} = -m*lambda*S_t^{lambda,i1...im} dt
                          + S_t^{lambda,i1...i_{m-1}} o dz_t^{im}

The output head maps signature states to simplex weights, ensuring the
generated price surface is a convex combination of preregistered feasible
anchors and thus inherits exact feasibility.

# Custom implementation — Context7 found no library equivalent (paper Eq. M8)
"""

import numpy as np
from typing import Optional, Tuple, Dict, List
from scipy.special import softmax


# ---------------------------------------------------------------------------
# Fading signature utilities
# ---------------------------------------------------------------------------

def compute_fading_signature_update(
    S_prev: np.ndarray,
    z_prev: np.ndarray,
    z_curr: np.ndarray,
    lam: float,
    depth: int,
    state_dim: int,
) -> np.ndarray:
    """
    One-step update of truncated fading signature state.

    Implements discrete approximation to the signature triangular SDE:
      S_t^{m,I} = S_{t-1}^{m,I} * exp(-m*lambda*dt) + S_{t-1}^{m-1,I'} * (z_t - z_{t-1})

    Parameters
    ----------
    S_prev : ndarray, shape (n_sig_features,)
        Previous signature state (all levels concatenated).
    z_prev : ndarray, shape (state_dim,)
        Previous path observation.
    z_curr : ndarray, shape (state_dim,)
        Current path observation.
    lam : float
        Fading rate lambda > 0.
    depth : int
        Truncation depth M.
    state_dim : int
        Dimension of the observed path z.

    Returns
    -------
    ndarray, shape (n_sig_features,)
        Updated fading signature state.
    """
    dz = z_curr - z_prev  # (state_dim,)
    # Build index structure for levels 0..depth
    # Level 0: scalar constant = 1
    # Level 1: S^{1,i} = S^{1,i}_prev * exp(-lambda) + dz^i
    # Level m: S^{m,I,j} = S^{m,I,j}_prev * exp(-m*lambda) + S^{m-1,I}_prev * dz^j

    # We store levels flat: [level-0(1), level-1(d), level-2(d^2), ...]
    level_sizes = [state_dim ** m for m in range(depth + 1)]
    total_size = sum(level_sizes)
    S_new = np.zeros(total_size)

    # Unpack prev levels
    levels_prev = []
    offset = 0
    for m in range(depth + 1):
        sz = level_sizes[m]
        levels_prev.append(S_prev[offset:offset + sz].copy())
        offset += sz

    # Level 0: constant 1 (not updated)
    levels_new = [np.array([1.0])]

    # Levels 1..depth
    for m in range(1, depth + 1):
        decay = np.exp(-m * lam)
        # Outer product of level m-1 with dz to get the increment term
        prev = levels_prev[m - 1]  # shape: (d^{m-1},)
        # outer(prev, dz) shape: (d^{m-1}, d) → flatten to (d^m,)
        increment_term = np.outer(prev, dz).ravel()
        updated = levels_prev[m] * decay + increment_term
        levels_new.append(updated)

    # Concatenate
    S_new = np.concatenate(levels_new)
    return S_new


def signature_feature_dim(state_dim: int, depth: int) -> int:
    """Total fading signature feature dimension for given state_dim and depth."""
    return sum(state_dim ** m for m in range(depth + 1))


def build_fading_signatures(
    path: np.ndarray,
    lam: float,
    depth: int,
) -> np.ndarray:
    """
    Build fading signature states for a full path.

    Parameters
    ----------
    path : ndarray, shape (T, state_dim)
    lam : float
        Fading rate.
    depth : int
        Truncation depth M.

    Returns
    -------
    ndarray, shape (T, n_sig_features)
    """
    T, state_dim = path.shape
    n_features = signature_feature_dim(state_dim, depth)
    S = np.zeros((T, n_features))
    # Initialize level-0 = 1
    S[0, 0] = 1.0
    for t in range(1, T):
        S[t] = compute_fading_signature_update(
            S[t - 1], path[t - 1], path[t], lam, depth, state_dim
        )
    return S


# ---------------------------------------------------------------------------
# M8 model
# ---------------------------------------------------------------------------

class M8FadingSignature:
    """
    Fading-signature-field generator (M8).

    Architecture:
    - Observable state: surface + SPX spot + realized variance.
    - Fading signature of depth M and rate lambda.
    - Readout: linear map L from signature to simplex weights.
    - Output: c_t = sum_j softmax_j(L @ S_t) * c_j^anchor.

    Feasibility guarantee: if all anchors c_j^anchor are admissible, then
    every output is admissible (convex combination of admissible surfaces).

    Parameters
    ----------
    k_grid : ndarray, (n_k,)
    tau_grid : ndarray, (n_tau,)
    depth : int
        Signature truncation depth M.
    lam : float
        Fading rate lambda.
    n_anchors : int
        Number of anchor price surfaces J.
    obs_state_dim : int
        Dimension of observable state z_t (default: n_k*n_tau + 2).
    seed : int
    """

    def __init__(
        self,
        k_grid: np.ndarray,
        tau_grid: np.ndarray,
        depth: int = 2,
        lam: float = 0.1,
        n_anchors: int = 10,
        obs_state_dim: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        self.k_grid = k_grid
        self.tau_grid = tau_grid
        self.n_k = len(k_grid)
        self.n_tau = len(tau_grid)
        self.depth = depth
        self.lam = lam
        self.n_anchors = n_anchors
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        # Default to a tractable state dim so depth-2 sig_dim stays manageable.
        # Full surface + 2 auxiliaries is 863 dims → sig_dim ≈ 745k which is
        # intractable for small training windows.  Cap at 20 by default;
        # callers needing the full surface must pass obs_state_dim explicitly.
        raw_dim = self.n_k * self.n_tau + 2
        self.obs_state_dim = obs_state_dim if obs_state_dim is not None else min(raw_dim, 20)
        self.sig_dim = signature_feature_dim(self.obs_state_dim, depth)
        # Learnable readout L: (n_anchors, sig_dim)
        self.L = self.rng.normal(0, 0.01, (n_anchors, self.sig_dim))
        self.anchors: Optional[np.ndarray] = None  # (n_anchors, n_k, n_tau)
        self.is_fitted = False

    def _select_anchors(self, surfaces: np.ndarray) -> np.ndarray:
        """
        Select J anchors from training surfaces via k-means centers (simplified).

        Returns
        -------
        ndarray, shape (n_anchors, n_k, n_tau) — feasible anchor surfaces
        """
        T = surfaces.shape[0]
        idx = self.rng.choice(T, size=min(self.n_anchors, T), replace=False)
        return surfaces[idx]  # shape (J, n_k, n_tau)

    def _build_obs_path(
        self,
        surfaces: np.ndarray,
        spot_series: Optional[np.ndarray] = None,
        rv_series: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Build observable path z_t = [surface_flat, log_spot, log_rv].

        Returns
        -------
        ndarray, shape (T, obs_state_dim)
        """
        T = surfaces.shape[0]
        flat = surfaces.reshape(T, -1)
        if spot_series is None:
            spot_series = np.ones(T) * 4500.0  # default SPX level
        if rv_series is None:
            rv_series = np.ones(T) * 0.04
        log_spot = np.log(spot_series + 1e-9).reshape(-1, 1)
        log_rv = np.log(rv_series + 1e-9).reshape(-1, 1)
        path = np.concatenate([flat, log_spot, log_rv], axis=1)
        # Truncate or pad to obs_state_dim
        if path.shape[1] > self.obs_state_dim:
            path = path[:, :self.obs_state_dim]
        elif path.shape[1] < self.obs_state_dim:
            pad = np.zeros((T, self.obs_state_dim - path.shape[1]))
            path = np.concatenate([path, pad], axis=1)
        return path

    def fit(
        self,
        surfaces_train: np.ndarray,
        spot_series: Optional[np.ndarray] = None,
        rv_series: Optional[np.ndarray] = None,
        lr: float = 0.1,
        epochs: int = 200,
    ) -> None:
        """
        Fit M8 on training surface panel.

        Parameters
        ----------
        surfaces_train : ndarray, shape (T, n_k, n_tau)
        spot_series : ndarray, shape (T,), optional
        rv_series : ndarray, shape (T,), optional
        lr : float
            Gradient-descent learning rate (default 0.1 to escape the
            near-uniform softmax plateau).
        epochs : int
            Number of gradient-descent epochs (default 200).
        """
        T = surfaces_train.shape[0]
        self.anchors = self._select_anchors(surfaces_train)
        path = self._build_obs_path(surfaces_train, spot_series, rv_series)

        # Build fading signatures
        sigs = build_fading_signatures(path, self.lam, self.depth)
        # (T, sig_dim)

        # Targets: price surfaces (here using surfaces directly; real code
        # would invert from total variance)
        targets = surfaces_train.reshape(T, -1)  # (T, n_k*n_tau)
        anchors_flat = self.anchors.reshape(self.n_anchors, -1)  # (J, d)

        # Fit L via gradient descent: minimize ||sum_j softmax_j(L s_t) c_j - c_{t+1}||^2
        for _ in range(epochs):
            total_loss = 0.0
            dL = np.zeros_like(self.L)
            for t in range(T - 1):
                s = sigs[t]  # (sig_dim,)
                logits = self.L @ s  # (n_anchors,)
                weights = softmax(logits)  # (n_anchors,)
                pred = weights @ anchors_flat  # (d,)
                err = pred - targets[t + 1]
                total_loss += np.dot(err, err)
                # Gradient via softmax Jacobian:
                # d_loss/d_logits = 2 * J_softmax^T @ (anchors_flat @ err)
                # where J_softmax_ij = w_i*(delta_ij - w_j)
                # => 2 * w * (err_anchor - dot(w, err_anchor))
                err_anchor = anchors_flat @ err        # (n_anchors,)
                d_logits = 2.0 * weights * (err_anchor - np.dot(weights, err_anchor))
                dL += np.outer(d_logits, s)
            self.L -= lr * dL / T

        self.sigs_train = sigs  # cache last training signatures
        self.path_last = path
        self.last_sig = sigs[-1].copy()  # warm-start default for generate_one_step
        self.is_fitted = True

    def generate_one_step(
        self,
        w_current: np.ndarray,
        sig_current: Optional[np.ndarray] = None,
        delta: float = 1.0,
        n_scenarios: int = 100,
        seed: Optional[int] = None,
        spot: float = 4500.0,
        rv: float = 0.04,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate one-step scenarios.

        Returns
        -------
        scenarios : ndarray, shape (n_scenarios, n_k, n_tau)
        sig_next : ndarray, shape (n_sig_features,) — updated signature
        """
        if not self.is_fitted:
            raise RuntimeError("M8 must be fitted before generating.")
        rng = np.random.default_rng(seed)

        # Build z_current
        z_flat = w_current.ravel()
        z_aux = np.array([np.log(spot + 1e-9), np.log(rv + 1e-9)])
        z_curr_vec = np.concatenate([z_flat, z_aux])
        if len(z_curr_vec) < self.obs_state_dim:
            z_curr_vec = np.concatenate([
                z_curr_vec, np.zeros(self.obs_state_dim - len(z_curr_vec))
            ])
        z_curr_vec = z_curr_vec[:self.obs_state_dim]

        if sig_current is None:
            # Use the final training signature so higher-level components
            # reflect actual path history rather than the cold-start [1,0,…].
            sig_current = self.last_sig.copy()

        # Update signature (deterministic step from w_current)
        z_prev_approx = z_curr_vec  # no previous available
        sig_next = compute_fading_signature_update(
            sig_current, z_prev_approx, z_curr_vec, self.lam, self.depth,
            self.obs_state_dim
        )

        # Compute simplex weights from signature
        logits = self.L @ sig_next  # (n_anchors,)
        weights_mean = softmax(logits)  # (n_anchors,)

        anchors_flat = self.anchors.reshape(self.n_anchors, -1)  # (J, d)
        base_pred = weights_mean @ anchors_flat  # (d,)

        # Add stochastic perturbation while preserving simplex structure
        # Perturb logits and re-softmax for each scenario
        noise_scale = 0.1 * np.sqrt(delta)
        logit_noise = rng.standard_normal((n_scenarios, self.n_anchors)) * noise_scale
        logits_scen = logits + logit_noise  # (n_scenarios, n_anchors)
        weights_scen = softmax(logits_scen, axis=1)  # (n_scenarios, n_anchors)
        scenarios_flat = weights_scen @ anchors_flat  # (n_scenarios, d)

        scenarios = scenarios_flat.reshape(n_scenarios, self.n_k, self.n_tau)
        return scenarios, sig_next

    def compute_violation_stats(
        self,
        scenarios: np.ndarray,
        k_grid: np.ndarray,
        tau_grid: np.ndarray,
        m_floor: float = 1e-3,
    ) -> Dict[str, float]:
        """Compute violation statistics on generated scenarios."""
        n_scen = scenarios.shape[0]
        floor_viols = np.any(scenarios < m_floor, axis=(1, 2))
        dtau = np.diff(tau_grid)
        calendar_viols = []
        for sc in scenarios:
            dw = np.diff(sc, axis=1) / dtau
            calendar_viols.append(np.any(dw < -1e-8))
        return {
            "floor_viol_freq": float(floor_viols.mean()),
            "calendar_viol_freq": float(np.mean(calendar_viols)),
            "n_scenarios": n_scen,
        }


# ---------------------------------------------------------------------------
# M8(0) ablation: zero-out all positive-level signature features
# ---------------------------------------------------------------------------

class M8AblationNoMemory(M8FadingSignature):
    """
    M8(0) ablation: signature positive-level coordinates are zeroed,
    leaving only the level-0 constant. Matched parameter budget.

    This replaces the depth>0 signature features with zeros,
    testing whether path memory matters.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

    def _zero_positive_levels(self, sig: np.ndarray) -> np.ndarray:
        """Zero out all signature features except level-0 constant."""
        zeroed = np.zeros_like(sig)
        zeroed[0] = 1.0  # keep level-0 = 1
        return zeroed

    def fit(
        self,
        surfaces_train: np.ndarray,
        spot_series=None,
        rv_series=None,
        lr: float = 0.1,
        epochs: int = 200,
    ) -> None:
        """Fit with zeroed positive-level signatures (ablation M8(0)).

        Trains the readout L on constant [1, 0, …] inputs so that L is
        genuinely different from the full M8's L, which uses real signatures.
        """
        T = surfaces_train.shape[0]
        self.anchors = self._select_anchors(surfaces_train)

        # Zeroed signatures: every timestep gets the constant level-0 state.
        sigs_zeroed = np.zeros((T, self.sig_dim))
        sigs_zeroed[:, 0] = 1.0  # level-0 always 1

        targets = surfaces_train.reshape(T, -1)
        anchors_flat = self.anchors.reshape(self.n_anchors, -1)

        for _ in range(epochs):
            dL = np.zeros_like(self.L)
            for t in range(T - 1):
                s = sigs_zeroed[t]
                logits = self.L @ s
                weights = softmax(logits)
                pred = weights @ anchors_flat
                err = pred - targets[t + 1]
                err_anchor = anchors_flat @ err
                d_logits = 2.0 * weights * (err_anchor - np.dot(weights, err_anchor))
                dL += np.outer(d_logits, s)
            self.L -= lr * dL / T

        self.sigs_train = sigs_zeroed
        zeroed = np.zeros(self.sig_dim)
        zeroed[0] = 1.0
        self.last_sig = zeroed  # ablation always starts from constant state
        self.is_fitted = True

    def generate_one_step(
        self,
        w_current: np.ndarray,
        sig_current: Optional[np.ndarray] = None,
        delta: float = 1.0,
        n_scenarios: int = 100,
        seed: Optional[int] = None,
        spot: float = 4500.0,
        rv: float = 0.04,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate with zeroed signatures."""
        if not self.is_fitted:
            raise RuntimeError("Must fit before generating.")
        rng = np.random.default_rng(seed)

        # Zeroed signature: only level-0
        sig_zeroed = np.zeros(self.sig_dim)
        sig_zeroed[0] = 1.0

        logits = self.L @ sig_zeroed
        weights_mean = softmax(logits)
        anchors_flat = self.anchors.reshape(self.n_anchors, -1)
        noise_scale = 0.1 * np.sqrt(delta)
        logit_noise = rng.standard_normal((n_scenarios, self.n_anchors)) * noise_scale
        logits_scen = logits + logit_noise
        weights_scen = softmax(logits_scen, axis=1)
        scenarios_flat = weights_scen @ anchors_flat
        scenarios = scenarios_flat.reshape(n_scenarios, self.n_k, self.n_tau)
        return scenarios, sig_zeroed
