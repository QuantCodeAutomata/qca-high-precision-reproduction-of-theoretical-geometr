"""
Experiment 7: Path-Memory Feasible Price-Surface Generator via Fading Signatures (M8).

Tests H6: M8 reduces one-step OOS Sobolev RMSE by at least 5% relative to M8(0).
Also tests deeper path memory (M>1 vs M=1) and regime transfer.
"""

import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.synthetic_surfaces import generate_daily_surfaces, DEFAULT_K_GRID, DEFAULT_TAU_GRID
from src.models.m8_fading_signature import M8FadingSignature, M8AblationNoMemory


RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

SEED = 42
N_DAYS_CALM = 200
N_DAYS_STRESS = 60
TRAIN_FRAC = 0.75
N_SCENARIOS = 100
DEPTH = 2        # M: signature truncation depth
LAM = 0.1        # lambda: fading rate
N_ANCHORS = 10
M_FLOOR = 1e-3


def sobolev_rmse(pred: np.ndarray, target: np.ndarray) -> float:
    """L2 RMSE as proxy for Sobolev RMSE."""
    return float(np.sqrt(np.mean((pred - target) ** 2)))


def run_exp7() -> dict:
    """Run Experiment 7: M8 fading-signature model evaluation and H6 test."""
    print("=" * 60)
    print("Experiment 7: Fading-Signature Generator M8 (H6 test)")
    print("=" * 60)

    k_grid = DEFAULT_K_GRID
    tau_grid = DEFAULT_TAU_GRID

    # Generate calm and stress panels
    print(f"Generating calm panel ({N_DAYS_CALM} days)...")
    calm_panel = generate_daily_surfaces(
        n_days=N_DAYS_CALM, k_grid=k_grid, tau_grid=tau_grid, seed=SEED, regime="calm"
    )
    print(f"Generating stress panel ({N_DAYS_STRESS} days)...")
    stress_panel = generate_daily_surfaces(
        n_days=N_DAYS_STRESS, k_grid=k_grid, tau_grid=tau_grid, seed=SEED + 100, regime="stress"
    )

    calm_surfaces = calm_panel["surfaces"]
    stress_surfaces = stress_panel["surfaces"]

    # Train on calm; test on both calm-held-out and stress
    train_end = int(N_DAYS_CALM * TRAIN_FRAC)
    train_surf = calm_surfaces[:train_end]
    test_calm = calm_surfaces[train_end:]
    test_stress = stress_surfaces

    print(f"Train: {train_end} | Test calm: {len(test_calm)} | Test stress: {len(test_stress)}")

    # -----------------------------------------------------------------------
    # Fit M8 (with memory, depth=DEPTH)
    # -----------------------------------------------------------------------
    print(f"\nFitting M8 (depth={DEPTH}, lambda={LAM}, n_anchors={N_ANCHORS})...")
    m8 = M8FadingSignature(
        k_grid, tau_grid, depth=DEPTH, lam=LAM, n_anchors=N_ANCHORS, seed=SEED
    )
    m8.fit(train_surf, lr=1e-3, epochs=20)
    print("M8 fitted.")

    # -----------------------------------------------------------------------
    # Fit M8(0) ablation (no memory)
    # -----------------------------------------------------------------------
    print("Fitting M8(0) ablation (no memory)...")
    m8_ablation = M8AblationNoMemory(
        k_grid, tau_grid, depth=DEPTH, lam=LAM, n_anchors=N_ANCHORS, seed=SEED
    )
    m8_ablation.fit(train_surf, lr=1e-3, epochs=20)
    print("M8(0) fitted.")

    # -----------------------------------------------------------------------
    # Evaluate on calm test set
    # -----------------------------------------------------------------------
    print("\nEvaluating on calm test set...")
    m8_rmse_calm, m8_ablation_rmse_calm = [], []
    m8_viol_calm, m8_ablation_viol_calm = [], []

    for t in range(len(test_calm)):
        scen_m8, _ = m8.generate_one_step(
            test_calm[t], n_scenarios=N_SCENARIOS, seed=SEED + t
        )
        scen_abl, _ = m8_ablation.generate_one_step(
            test_calm[t], n_scenarios=N_SCENARIOS, seed=SEED + t
        )
        if t > 0:
            m8_rmse_calm.append(sobolev_rmse(scen_m8.mean(axis=0), test_calm[t]))
            m8_ablation_rmse_calm.append(sobolev_rmse(scen_abl.mean(axis=0), test_calm[t]))

        vstat_m8 = m8.compute_violation_stats(scen_m8, k_grid, tau_grid, M_FLOOR)
        vstat_abl = m8_ablation.compute_violation_stats(scen_abl, k_grid, tau_grid, M_FLOOR)
        m8_viol_calm.append(vstat_m8["floor_viol_freq"] + vstat_m8["calendar_viol_freq"])
        m8_ablation_viol_calm.append(vstat_abl["floor_viol_freq"] + vstat_abl["calendar_viol_freq"])

    # -----------------------------------------------------------------------
    # Evaluate on stress test set (regime transfer)
    # -----------------------------------------------------------------------
    print("Evaluating on stress test set (regime transfer)...")
    m8_rmse_stress, m8_ablation_rmse_stress = [], []
    m8_viol_stress, m8_ablation_viol_stress = [], []

    for t in range(len(test_stress)):
        scen_m8, _ = m8.generate_one_step(
            test_stress[t], n_scenarios=N_SCENARIOS, seed=SEED + t + 1000
        )
        scen_abl, _ = m8_ablation.generate_one_step(
            test_stress[t], n_scenarios=N_SCENARIOS, seed=SEED + t + 1000
        )
        if t > 0:
            m8_rmse_stress.append(sobolev_rmse(scen_m8.mean(axis=0), test_stress[t]))
            m8_ablation_rmse_stress.append(sobolev_rmse(scen_abl.mean(axis=0), test_stress[t]))

        vstat_m8 = m8.compute_violation_stats(scen_m8, k_grid, tau_grid, M_FLOOR)
        vstat_abl = m8_ablation.compute_violation_stats(scen_abl, k_grid, tau_grid, M_FLOOR)
        m8_viol_stress.append(vstat_m8["floor_viol_freq"] + vstat_m8["calendar_viol_freq"])
        m8_ablation_viol_stress.append(vstat_abl["floor_viol_freq"] + vstat_abl["calendar_viol_freq"])

    # -----------------------------------------------------------------------
    # H6 test: M8 reduces OOS Sobolev RMSE by >= 5% vs M8(0)
    # -----------------------------------------------------------------------
    mean_rmse_m8_calm = float(np.mean(m8_rmse_calm)) if m8_rmse_calm else np.nan
    mean_rmse_abl_calm = float(np.mean(m8_ablation_rmse_calm)) if m8_ablation_rmse_calm else np.nan

    if not np.isnan(mean_rmse_m8_calm) and not np.isnan(mean_rmse_abl_calm):
        rmse_reduction_calm = (mean_rmse_abl_calm - mean_rmse_m8_calm) / (mean_rmse_abl_calm + 1e-12)
        h6_passes = bool(rmse_reduction_calm >= 0.05)
    else:
        rmse_reduction_calm = float("nan")
        h6_passes = False

    mean_rmse_m8_stress = float(np.mean(m8_rmse_stress)) if m8_rmse_stress else np.nan
    mean_rmse_abl_stress = float(np.mean(m8_ablation_rmse_stress)) if m8_ablation_rmse_stress else np.nan
    if not np.isnan(mean_rmse_m8_stress) and not np.isnan(mean_rmse_abl_stress):
        rmse_reduction_stress = (mean_rmse_abl_stress - mean_rmse_m8_stress) / (mean_rmse_abl_stress + 1e-12)
    else:
        rmse_reduction_stress = float("nan")

    print(f"\nH6 Results:")
    print(f"  M8 RMSE (calm):    {mean_rmse_m8_calm:.6f}")
    print(f"  M8(0) RMSE (calm): {mean_rmse_abl_calm:.6f}")
    print(f"  RMSE reduction (calm): {rmse_reduction_calm:.4f}")
    print(f"  H6 PASSES: {h6_passes}")
    print(f"  M8 RMSE (stress):    {mean_rmse_m8_stress:.6f}")
    print(f"  M8(0) RMSE (stress): {mean_rmse_abl_stress:.6f}")
    print(f"  RMSE reduction (stress): {rmse_reduction_stress:.4f}")

    # -----------------------------------------------------------------------
    # Plot
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    if m8_rmse_calm:
        axes[0].plot(m8_rmse_calm, label="M8 (memory)", alpha=0.8)
        axes[0].plot(m8_ablation_rmse_calm, label="M8(0) (no memory)", alpha=0.8, linestyle="--")
        axes[0].set_title("Sobolev RMSE — Calm Test Set")
        axes[0].set_xlabel("Test Day")
        axes[0].set_ylabel("RMSE")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

    if m8_rmse_stress:
        axes[1].plot(m8_rmse_stress, label="M8 (memory)", alpha=0.8)
        axes[1].plot(m8_ablation_rmse_stress, label="M8(0) (no memory)", alpha=0.8, linestyle="--")
        axes[1].set_title("Sobolev RMSE — Stress Test Set (Regime Transfer)")
        axes[1].set_xlabel("Test Day")
        axes[1].set_ylabel("RMSE")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

    plt.suptitle(f"H6 Test: M8 vs M8(0) | RMSE reduction (calm) = {rmse_reduction_calm:.1%}")
    plt.tight_layout()
    plot_path = RESULTS_DIR / "exp_7_m8_rmse.png"
    plt.savefig(plot_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"Plot saved: {plot_path}")

    results = {
        "experiment": "exp_7",
        "h6_test": {
            "m8_rmse_calm": mean_rmse_m8_calm,
            "m8_ablation_rmse_calm": mean_rmse_abl_calm,
            "rmse_reduction_calm_pct": float(rmse_reduction_calm * 100) if not np.isnan(rmse_reduction_calm) else None,
            "m8_rmse_stress": mean_rmse_m8_stress,
            "m8_ablation_rmse_stress": mean_rmse_abl_stress,
            "rmse_reduction_stress_pct": float(rmse_reduction_stress * 100) if not np.isnan(rmse_reduction_stress) else None,
            "h6_passes": h6_passes,
        },
        "arbitrage_integrity": {
            "m8_mean_viol_calm": float(np.mean(m8_viol_calm)) if m8_viol_calm else None,
            "m8_mean_viol_stress": float(np.mean(m8_viol_stress)) if m8_viol_stress else None,
        },
        "configuration": {
            "depth": DEPTH,
            "lambda": LAM,
            "n_anchors": N_ANCHORS,
            "train_days": train_end,
            "seed": SEED,
        },
    }

    out_path = RESULTS_DIR / "exp_7_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved: {out_path}")
    return results


if __name__ == "__main__":
    run_exp7()
