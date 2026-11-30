"""Hero chart: propensity score overlap before and after ATT weighting.

Uses the exact simulation of ``src/run.py`` (n=5,000, true ATT +50, seed 0)
and the propensity model ``estimate_propensity``. The right panel uses the
same ATT weights as ``ipw_att``: treated units weight 1, controls e/(1-e).
The naive difference, IPW ATT and weighted-control mean |SMD| in the titles
are computed below.

Run:  python case-studies/04-propensity-score/docs/make_hero.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from psm import estimate_propensity, ipw_att  # noqa: E402
from psm_simulate import simulate_observational  # noqa: E402

OUT = Path(__file__).resolve().parent / "hero.png"

# Same settings as src/run.py.
N = 5000
TRUE_EFFECT = 50.0
SEED = 0


def mean_abs_smd(X: np.ndarray, T: np.ndarray, w: np.ndarray) -> float:
    """Mean |SMD| across covariates, with weights w (pooled unweighted SD)."""
    t, c = T == 1, T == 0
    mt = np.average(X[t], axis=0, weights=w[t])
    mc = np.average(X[c], axis=0, weights=w[c])
    sd = np.sqrt((X[t].var(axis=0, ddof=1) + X[c].var(axis=0, ddof=1)) / 2)
    return float(np.mean(np.abs((mt - mc) / sd)))


def main() -> None:
    X, T, Y, _ = simulate_observational(n=N, true_effect=TRUE_EFFECT, seed=SEED)
    ps = estimate_propensity(X, T)
    naive = float(Y[T == 1].mean() - Y[T == 0].mean())
    ipw = ipw_att(X, T, Y)

    w = np.where(T == 1, 1.0, ps / (1 - ps))
    smd_raw = mean_abs_smd(X, T, np.ones_like(ps))
    smd_w = mean_abs_smd(X, T, w)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    bins = np.linspace(0, 1, 40)

    axes[0].hist(ps[T == 1], bins=bins, alpha=0.6, color="#d62728", density=True,
                 label=f"Treated (n={(T == 1).sum():,})")
    axes[0].hist(ps[T == 0], bins=bins, alpha=0.6, color="#1f77b4", density=True,
                 label=f"Control (n={(T == 0).sum():,})")
    axes[0].set_xlabel("Propensity score")
    axes[0].set_ylabel("Density")
    axes[0].set_title(
        f"Raw: treated have higher propensity\n"
        f"naive diff {naive:+.1f}, mean |SMD| {smd_raw:.2f}"
    )
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(ps[T == 1], bins=bins, alpha=0.6, color="#d62728",
                 weights=w[T == 1], density=True, label="Treated (weight 1)")
    axes[1].hist(ps[T == 0], bins=bins, alpha=0.6, color="#1f77b4",
                 weights=w[T == 0], density=True, label="Control (weight e/(1-e))")
    axes[1].set_xlabel("Propensity score")
    axes[1].set_title(
        f"ATT weighting: controls reweighted to look like the treated\n"
        f"IPW ATT {ipw:+.1f}, mean |SMD| {smd_w:.2f}"
    )
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(
        f"Case 04: ATT weighting moves the estimate from {naive:+.1f} (naive) "
        f"to {ipw:+.1f}; true ATT {TRUE_EFFECT:+.0f}",
        fontsize=12, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(OUT, dpi=140, bbox_inches="tight", metadata={"Software": None})
    print(f"treated {(T == 1).sum()}, naive {naive:.3f}, IPW ATT {ipw:.3f}, "
          f"mean |SMD| {smd_raw:.3f} -> {smd_w:.3f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
