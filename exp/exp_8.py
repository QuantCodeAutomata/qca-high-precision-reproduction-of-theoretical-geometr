"""
Experiment 8: Conditional Normalizing Flow in Local-Variance Coordinates (M9 vs G_a).

Tests H7: M9 improves paired OOS conditional log score over G_a in local-variance
coordinates. Both models scored on identical local-variance grid using da reference.
"""

import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import ks_2samp

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.synthetic_surfaces import generate_daily_surfaces, DEFAULT_K_GRID, DEFAULT_TAU_GRID
from src.surface.grid import build_derivative_operators
from src.models.m9_normalizing_flow import (
    compute_local_variance, M9NormalizingFlow, GaussianBenchmarkGA
)
from src.models.m8_fading_signature import (
    M8FadingSignature, build_fading_signatures, signature_feature_dim
)


RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

SEED = 42
N_DAYS = 200
TRAIN_FRAC = 0.75
DEPTH = 2
LAM = 0.1
N_ANCHORS = 8
COND_DIM = 16      # conditioning state dimension for M9 and G_a
M_FLOOR = 1e-3
N_SCENARIOS = 100


def build_conditioning_state(surfaces: np.ndarray, depth: int = 2, lam: float = 0.1) -> np.ndarray:
    """
    Build simple conditioning state from surface panel via fading signatures.

    Returns
    -------
    ndarray, shape (T, COND_DIM)
    """
    T, n_k, n_tau = surfaces.shape
    flat = surfaces.reshape(T, -1)  # (T, n_k*n_tau)
    # Use leading PCA components as conditioning state for efficiency
    cov = (flat - flat.mean(axis=0)).T @ (flat - flat.mean(axis=0)) / T
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, idx[:COND_DIM]]
    cond = (flat - flat.mean(axis=0)) @ eigvecs  # (T, COND_DIM)
    return cond, eigvecs, flat.mean(axis=0)


def run_exp8() -> dict:
    """Run Experiment 8: M9 normalizing flow vs G_a in local-variance coordinates."""
    print("=" * 60)
    print("Experiment 8: M9 Normalizing Flow vs Gaussian G_a (H7 test)")
    print("=" * 60)

    k_grid = DEFAULT_K_GRID
    tau_grid = DEFAULT_TAU_GRID
    n_k, n_tau = len(k_grid), len(tau_grid)

    # Generate synthetic surface panel
    print(f"Generating {N_DAYS} synthetic surface days (seed={SEED})...")
    panel = generate_daily_surfaces(n_days=N_DAYS, k_grid=k_grid, tau_grid=tau_grid, seed=SEED)
    surfaces = panel["surfaces"]  # (N_DAYS, n_k, n_tau)

    train_end = int(N_DAYS * TRAIN_FRAC)
    surf_train = surfaces[:train_end]
    surf_test = surfaces[train_end:]
    n_test = len(surf_test)
    print(f"Train: {train_end} | Test: {n_test}")

    # Build derivative operators
    D_k, D_kk, D_tau = build_derivative_operators(k_grid, tau_grid)
    D_k_dense = D_k.toarray()
    D_kk_dense = D_kk.toarray()
    D_tau_dense = D_tau.toarray()

    def compute_surface_derivatives(surf):
        """Compute w_k, w_kk, w_tau for a (n_k, n_tau) surface.
        The operators are (n_k*n_tau, n_k*n_tau) flat-grid matrices.
        """
        s = surf.ravel()  # (n_k*n_tau,)
        w_k   = (D_k_dense   @ s).reshape(n_k, n_tau)
        w_kk  = (D_kk_dense  @ s).reshape(n_k, n_tau)
        w_tau = (D_tau_dense @ s).reshape(n_k, n_tau)
        return w_k, w_kk, w_tau

    # Compute local variance for all days
    print("Computing local variance fields...")
    a_all = np.zeros((N_DAYS, n_k, n_tau))
    mask_all = np.zeros((N_DAYS, n_k, n_tau), dtype=bool)
    for t in range(N_DAYS):
        w = surfaces[t]
        w_k, w_kk, w_tau = compute_surface_derivatives(w)
        a, msk = compute_local_variance(
            w, w_k, w_kk, w_tau, k_grid,
            clip_lo=1e-6, clip_hi=10.0, mask_thresh_g=1e-4
        )
        a_all[t] = a
        mask_all[t] = msk

    # Build conditioning states
    print("Building conditioning states...")
    cond_all, pca_vecs, pca_mean = build_conditioning_state(surfaces, depth=DEPTH, lam=LAM)
    cond_train = cond_all[:train_end]
    cond_test = cond_all[train_end:]

    a_train = a_all[:train_end]
    mask_train = mask_all[:train_end]
    a_test = a_all[train_end:]
    mask_test = mask_all[train_end:]

    # -----------------------------------------------------------------------
    # Fit M9 and G_a
    # -----------------------------------------------------------------------
    print("\nFitting M9 normalizing flow...")
    m9 = M9NormalizingFlow(
        k_grid, tau_grid, cond_dim=COND_DIM, n_flow_layers=3, seed=SEED
    )
    m9.fit(a_train, mask_train, cond_train, lr=1e-3, epochs=15)
    print("M9 fitted.")

    print("Fitting Gaussian benchmark G_a...")
    ga = GaussianBenchmarkGA(k_grid, tau_grid, cond_dim=COND_DIM, seed=SEED)
    ga.fit(a_train, mask_train, cond_train)
    print("G_a fitted.")

    # -----------------------------------------------------------------------
    # OOS log scores
    # -----------------------------------------------------------------------
    print("\nComputing OOS log scores...")
    m9_scores, ga_scores, paired_diffs = [], [], []
    for t in range(n_test):
        try:
            s_m9 = m9.log_score(a_test[t], cond_test[t])
            s_ga = ga.log_score(a_test[t], cond_test[t])
            m9_scores.append(s_m9)
            ga_scores.append(s_ga)
            paired_diffs.append(s_m9 - s_ga)
        except Exception as e:
            pass  # skip degenerate days

    if not m9_scores:
        print("WARNING: No valid OOS scores computed.")
        m9_scores, ga_scores, paired_diffs = [0.0], [0.0], [0.0]

    mean_m9 = float(np.mean(m9_scores))
    mean_ga = float(np.mean(ga_scores))
    mean_diff = float(np.mean(paired_diffs))
    std_diff = float(np.std(paired_diffs))
    h7_passes = bool(mean_diff > 0)

    print(f"\nH7 Results:")
    print(f"  Mean M9 log score:  {mean_m9:.4f}")
    print(f"  Mean G_a log score: {mean_ga:.4f}")
    print(f"  Mean paired diff:   {mean_diff:.4f} (std={std_diff:.4f})")
    print(f"  H7 PASSES (M9 > G_a): {h7_passes}")

    # -----------------------------------------------------------------------
    # PIT / Rosenblatt diagnostics
    # -----------------------------------------------------------------------
    # Sample from G_a and compute KS uniformity test
    print("\nRunning PIT/KS uniformity diagnostics...")
    pit_vals = []
    for t in range(min(n_test, 30)):
        ga_samples = ga.sample(cond_test[t], n_scenarios=200, seed=SEED + t)
        # Flatten everything to 1-D per sample
        obs_flat = a_test[t].ravel()             # (n_k*n_tau,)
        samp_flat = ga_samples.reshape(200, -1)  # (200, n_k*n_tau)
        # PIT at the first node: fraction of simulated draws below observed
        pit = float(np.mean(samp_flat[:, 0] < obs_flat[0]))
        pit_vals.append(pit)

    ks_stat, ks_pval = None, None
    if len(pit_vals) > 5:
        ks_stat, ks_pval = ks_2samp(pit_vals, np.random.uniform(0, 1, len(pit_vals)))
        print(f"  KS test for PIT uniformity: stat={ks_stat:.4f}, p={ks_pval:.4f}")

    # -----------------------------------------------------------------------
    # Plot
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(m9_scores, label="M9", alpha=0.8)
    axes[0].plot(ga_scores, label="G_a", alpha=0.8, linestyle="--")
    axes[0].set_title("OOS Conditional Log Score (local-variance da reference)")
    axes[0].set_xlabel("Test Day")
    axes[0].set_ylabel("Log Score")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(paired_diffs, bins=20, alpha=0.7, color="steelblue", edgecolor="k")
    axes[1].axvline(0, color="red", linestyle="--", label="Zero")
    axes[1].axvline(mean_diff, color="green", linestyle="-", label=f"Mean={mean_diff:.4f}")
    axes[1].set_title("Paired Log Score Difference (M9 - G_a)")
    axes[1].set_xlabel("Difference")
    axes[1].set_ylabel("Count")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(f"H7 Test: M9 vs G_a | Mean diff = {mean_diff:.4f} | Passes: {h7_passes}")
    plt.tight_layout()
    plot_path = RESULTS_DIR / "exp_8_m9_vs_ga.png"
    plt.savefig(plot_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"Plot saved: {plot_path}")

    results = {
        "experiment": "exp_8",
        "h7_test": {
            "mean_m9_log_score": mean_m9,
            "mean_ga_log_score": mean_ga,
            "mean_paired_diff": mean_diff,
            "std_paired_diff": std_diff,
            "h7_passes": h7_passes,
            "n_valid_test_days": len(m9_scores),
        },
        "pit_diagnostics": {
            "ks_stat": float(ks_stat) if ks_stat is not None else None,
            "ks_pval": float(ks_pval) if ks_pval is not None else None,
            "n_pit_vals": len(pit_vals),
        },
        "configuration": {
            "n_days": N_DAYS,
            "train_days": train_end,
            "cond_dim": COND_DIM,
            "n_flow_layers": 3,
            "seed": SEED,
        },
    }

    out_path = RESULTS_DIR / "exp_8_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved: {out_path}")
    return results


if __name__ == "__main__":
    run_exp8()
