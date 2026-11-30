"""Hero chart: cumulative Type-I error under H0 for naive peeking, mSPRT and Pocock.

Uses the exact H0 setup of ``src/run.py``: 500 simulated experiments (seeds
0-499), 3,000 users per arm, alpha 0.05, naive peeking and mSPRT looking
every 100 users, Pocock with K=5 looks. Each curve is the share of runs that
the case's own test function (``naive_peeking_test``, ``msprt_sequential_test``,
``pocock_sequential_test``) has rejected by sample size n, so the right-hand
end of each curve equals the rejection rate ``run.py`` prints. The labels
and title are computed from those curves.

Run:  python case-studies/05-sequential-testing/docs/make_hero.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from seq_simulate import simulate_stream  # noqa: E402
from sequential import (  # noqa: E402
    msprt_sequential_test,
    naive_peeking_test,
    pocock_sequential_test,
)

OUT = Path(__file__).resolve().parent / "hero.png"

# Same settings as src/run.py (H0 block).
N_SIMS = 500
N_PER_ARM = 3000
ALPHA = 0.05
LOOK_EVERY = 100
K = 5


def main() -> None:
    tests = {
        f"Naive (peek every {LOOK_EVERY})": (
            "#d62728", lambda a, b: naive_peeking_test(a, b, alpha=ALPHA, look_every=LOOK_EVERY)),
        "mSPRT (always-valid)": (
            "#2ca02c", lambda a, b: msprt_sequential_test(a, b, alpha=ALPHA,
                                                          look_every=LOOK_EVERY)),
        f"Pocock (K={K} looks)": (
            "#1f77b4", lambda a, b: pocock_sequential_test(a, b, alpha=ALPHA, K=K)),
    }
    stops = {name: [] for name in tests}
    for s in range(N_SIMS):
        y_t, y_c = simulate_stream(n_per_arm=N_PER_ARM, true_effect=0.0, seed=s)
        for name, (_, fn) in tests.items():
            r = fn(y_t, y_c)
            stops[name].append(r.stopped_at if r.rejected else np.inf)

    grid = np.arange(LOOK_EVERY, N_PER_ARM + 1, LOOK_EVERY)
    curves = {name: np.array([(np.array(v) <= n).mean() * 100 for n in grid])
              for name, v in stops.items()}
    final = {name: c[-1] for name, c in curves.items()}

    fig, ax = plt.subplots(figsize=(10, 5))
    for name, (color, _) in tests.items():
        ax.step(grid, curves[name], where="post", color=color, lw=2,
                label=f"{name}: {final[name]:.1f}%")
    ax.axhline(ALPHA * 100, color="black", ls="--", lw=1, alpha=0.6,
               label=f"α = {ALPHA:.0%}")
    ax.set_xlabel("Sample size per arm")
    ax.set_ylabel("Cumulative Type-I error (%)")
    naive_name, msprt_name, pocock_name = tests
    msprt_max = curves[msprt_name].max()
    msprt_text = (f"mSPRT stays ≤ {ALPHA:.0%} at every look ({final[msprt_name]:.1f}%)"
                  if msprt_max <= ALPHA * 100 else f"mSPRT ends at {final[msprt_name]:.1f}%")
    ax.set_title(
        f"Case 05: under H0, naive peeking inflates Type-I to {final[naive_name]:.1f}% "
        f"by n={N_PER_ARM:,} per arm;\n{msprt_text}, Pocock (K={K}) "
        f"{final[pocock_name]:.1f}% ({N_SIMS} simulations)"
    )
    ax.legend(loc="center right", fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT, dpi=140, bbox_inches="tight", metadata={"Software": None})
    print({name: round(v, 2) for name, v in final.items()})
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
