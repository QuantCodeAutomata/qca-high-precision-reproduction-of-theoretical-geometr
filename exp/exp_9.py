"""
Experiment 9: Functional Vega Hedging — Field Hedge versus Bucket Regression (H4).

Tests H4: the covariance-based field hedge reduces OOS vega P&L variance by
at least 10% relative to bucket regression.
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
from src.surface.grid import sobolev_h2_matrix
from src.surface.kl_pca import compute_increments, estimate_covariance_operator
from src.hedging.vega_hedge import (
    build_test_books,
    build_hedge_instruments,
    compute_field_hedge_weights,
    fit_bucket_regression_hedge,
    evaluate_hedge_out_of_sample,
    define_buckets,
)


RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

SEED = 42
N_DAYS = 500
TRAIN_FRAC = 0.75
N_BOOKS = 3
N_INSTRUMENTS = 5
N_K_BUCKETS = 3
N_TAU_BUCKETS = 2
REGULARISATION = 1e-6


def run_exp9() -> dict:
    """Run Experiment 9: functional vega hedging H4 test."""
    print("=" * 60)
    print("Experiment 9: Functional Vega Hedging (H4 test)")
    print("=" * 60)

    k_grid = DEFAULT_K_GRID
    tau_grid = DEFAULT_TAU_GRID
    n_k, n_tau = len(k_grid), len(tau_grid)
    d = n_k * n_tau

    # Generate surface panel
    print(f"Generating {N_DAYS} synthetic surface days (seed={SEED})...")
    panel = generate_daily_surfaces(n_days=N_DAYS, k_grid=k_grid, tau_grid=tau_grid, seed=SEED)
    surfaces = panel["surfaces"]  # (N_DAYS, n_k, n_tau)

    train_end = int(N_DAYS * TRAIN_FRAC)
    surf_train = surfaces[:train_end]
    surf_test = surfaces[train_end:]
    n_test = len(surf_test)
    print(f"Train: {train_end} | Test: {n_test}")

    # Build Sobolev matrix
    M_sob = sobolev_h2_matrix(k_grid, tau_grid)

    # Estimate covariance operator on training increments
    print("Estimating covariance operator...")
    increments_flat = compute_increments(surf_train)  # (T-1, d) already flattened
    C = estimate_covariance_operator(increments_flat, sobolev_matrix=M_sob)  # (d, d)
    print(f"Covariance operator shape: {C.shape}")

    # Build test books and hedge instruments
    print("Building test books and hedge instruments...")
    books = build_test_books(k_grid, tau_grid, n_books=N_BOOKS, seed=SEED)
    eta_matrix = build_hedge_instruments(k_grid, tau_grid, n_instruments=N_INSTRUMENTS, seed=SEED)
    eta_flat = eta_matrix.reshape(N_INSTRUMENTS, -1)  # (n_instr, d)

    # Define bucket partition for bucket-regression baseline
    bucket_assignments = define_buckets(k_grid, tau_grid, N_K_BUCKETS, N_TAU_BUCKETS)

    # OOS increments (already flattened from compute_increments)
    increments_test_flat = compute_increments(surf_test)

    # Evaluate each book
    all_book_results = {}
    h4_votes = []

    for book_idx, nu in enumerate(books):
        nu_flat = nu.ravel()

        # Field hedge weights
        alpha_field, residual_lb = compute_field_hedge_weights(
            nu_flat, eta_flat, C, M_sobolev=None, regularisation=REGULARISATION
        )

        # Bucket regression hedge: returns (beta_buckets, bucket_flat)
        bucket_info = fit_bucket_regression_hedge(
            nu_flat, eta_flat, bucket_assignments, increments_flat
        )

        # OOS evaluation with new bucket_info signature
        oos = evaluate_hedge_out_of_sample(
            increments_test_flat, nu_flat, eta_flat, alpha_field, bucket_info
        )

        # Audit: realized-to-lower-bound ratio
        nu_C_nu = float(nu_flat @ C @ nu_flat)
        realized_lb_ratio = oos["field_hedge_pnl_var"] / (nu_C_nu + 1e-12)

        beta_buckets, _ = bucket_info
        book_res = {
            "book_idx": book_idx,
            "unhedged_pnl_var": oos["unhedged_pnl_var"],
            "field_hedge_pnl_var": oos["field_hedge_pnl_var"],
            "bucket_hedge_pnl_var": oos["bucket_hedge_pnl_var"],
            "variance_reduction_field_vs_bucket": oos["variance_reduction_field_vs_bucket"],
            "theoretical_lower_bound": float(residual_lb),
            "realized_to_lb_ratio": realized_lb_ratio,
            "passes_h4": oos["passes_h4"],
            "field_weights": alpha_field.tolist(),
            "bucket_weights": beta_buckets.tolist(),
        }
        all_book_results[f"book_{book_idx}"] = book_res
        h4_votes.append(oos["passes_h4"])

        print(f"\nBook {book_idx}:")
        print(f"  Unhedged var:     {oos['unhedged_pnl_var']:.6f}")
        print(f"  Field hedge var:  {oos['field_hedge_pnl_var']:.6f}")
        print(f"  Bucket hedge var: {oos['bucket_hedge_pnl_var']:.6f}")
        print(f"  Var reduction:    {oos['variance_reduction_field_vs_bucket']:.4f}")
        print(f"  H4 passes:        {oos['passes_h4']}")

    h4_overall = sum(h4_votes) >= len(h4_votes) // 2 + 1  # majority vote
    print(f"\n=== H4 OVERALL: {h4_overall} ({sum(h4_votes)}/{len(h4_votes)} books) ===")

    # -----------------------------------------------------------------------
    # Plot
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    book_labels = [f"Book {i}" for i in range(N_BOOKS)]
    unhedged_vars = [all_book_results[f"book_{i}"]["unhedged_pnl_var"] for i in range(N_BOOKS)]
    field_vars = [all_book_results[f"book_{i}"]["field_hedge_pnl_var"] for i in range(N_BOOKS)]
    bucket_vars = [all_book_results[f"book_{i}"]["bucket_hedge_pnl_var"] for i in range(N_BOOKS)]

    x = np.arange(N_BOOKS)
    width = 0.25
    axes[0].bar(x - width, unhedged_vars, width, label="Unhedged", alpha=0.8)
    axes[0].bar(x, field_vars, width, label="Field Hedge", alpha=0.8)
    axes[0].bar(x + width, bucket_vars, width, label="Bucket Regression", alpha=0.8)
    axes[0].set_title("Vega P&L Variance by Book")
    axes[0].set_xlabel("Book")
    axes[0].set_ylabel("Realized Variance")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(book_labels)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis="y")

    var_reductions = [
        all_book_results[f"book_{i}"]["variance_reduction_field_vs_bucket"] for i in range(N_BOOKS)
    ]
    colors = ["green" if v >= 0.10 else "red" for v in var_reductions]
    axes[1].bar(book_labels, var_reductions, color=colors, alpha=0.8, edgecolor="k")
    axes[1].axhline(0.10, color="black", linestyle="--", label="H4 threshold (10%)")
    axes[1].set_title("Variance Reduction: Field vs Bucket Hedge")
    axes[1].set_xlabel("Book")
    axes[1].set_ylabel("Variance Reduction Fraction")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis="y")

    plt.suptitle(f"H4 Test: Field Hedge vs Bucket Regression | Overall: {h4_overall}")
    plt.tight_layout()
    plot_path = RESULTS_DIR / "exp_9_vega_hedging.png"
    plt.savefig(plot_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"Plot saved: {plot_path}")

    results = {
        "experiment": "exp_9",
        "h4_overall": h4_overall,
        "h4_votes": h4_votes,
        "books": all_book_results,
        "configuration": {
            "n_days": N_DAYS,
            "train_days": train_end,
            "n_books": N_BOOKS,
            "n_instruments": N_INSTRUMENTS,
            "regularisation": REGULARISATION,
            "seed": SEED,
        },
    }

    out_path = RESULTS_DIR / "exp_9_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved: {out_path}")
    return results


if __name__ == "__main__":
    run_exp9()
