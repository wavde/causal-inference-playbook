"""Hero chart: CUPED variance reduction in action.

Uses the exact setup of ``src/run.py`` (n=20,000, true effect +3, rho=0.7,
seed 42). The left panel is the raw outcome, the right panel the CUPED-adjusted
outcome with theta estimated on the pooled sample (as in ``cuped_ab_test``).
Every number in the titles is computed below: the variance reduction from the
two histograms' data, and the SE cut from ``naive_ab_test`` vs ``cuped_ab_test``.

Run:  python case-studies/01-ab-cuped/docs/make_hero.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from cuped import apply_cuped, compute_theta, cuped_ab_test, naive_ab_test  # noqa: E402
from cuped_simulate import simulate_experiment  # noqa: E402

OUT = Path(__file__).resolve().parent / "hero.png"

# Same settings as src/run.py.
N = 20_000
TRUE_EFFECT = 3.0
RHO = 0.7
SEED = 42


def main() -> None:
    df = simulate_experiment(n=N, true_effect=TRUE_EFFECT, correlation=RHO, seed=SEED)
    y = df["minutes"].to_numpy()
    x = df["pre_minutes"].to_numpy()
    t = df["treatment"].to_numpy()

    theta = compute_theta(y, x)
    y_adj = apply_cuped(y, x, theta)
    naive = naive_ab_test(df, outcome="minutes", treatment="treatment")
    cuped = cuped_ab_test(df, outcome="minutes", treatment="treatment", covariate="pre_minutes")
    var_reduction = (1 - y_adj.var() / y.var()) * 100
    se_cut = (1 - cuped.std_error / naive.std_error) * 100

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    bins_raw = np.linspace(y.min(), y.max(), 50)
    bins_adj = np.linspace(y_adj.min(), y_adj.max(), 50)

    axes[0].hist(y[t == 0], bins=bins_raw, alpha=0.55, color="#1f77b4", label="Control")
    axes[0].hist(y[t == 1], bins=bins_raw, alpha=0.55, color="#d62728", label="Treatment")
    axes[0].set_title(
        f"Raw outcome (minutes watched)\nstd = {y.std():.1f}, "
        f"effect SE = {naive.std_error:.3f}"
    )
    axes[0].set_xlabel("Minutes")
    axes[0].set_ylabel("Count")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(y_adj[t == 0], bins=bins_adj, alpha=0.55, color="#1f77b4", label="Control")
    axes[1].hist(y_adj[t == 1], bins=bins_adj, alpha=0.55, color="#d62728", label="Treatment")
    axes[1].set_title(
        f"CUPED-adjusted (θ={theta:.2f})\nstd = {y_adj.std():.1f}, "
        f"effect SE = {cuped.std_error:.3f}"
    )
    axes[1].set_xlabel("Y - θ·(X - mean X)")
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(
        f"Case 01: CUPED soaks up pre-period signal (ρ={RHO}), cutting variance by "
        f"{var_reduction:.0f}% and the effect SE by {se_cut:.1f}%",
        fontsize=12, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(OUT, dpi=140, bbox_inches="tight", metadata={"Software": None})
    print(f"variance reduction {var_reduction:.2f}%, SE {naive.std_error:.4f} -> "
          f"{cuped.std_error:.4f} ({se_cut:.2f}% smaller), theta {theta:.3f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
