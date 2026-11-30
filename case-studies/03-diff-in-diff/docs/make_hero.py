"""Hero chart: event-study DiD coefficients with 95% CIs.

Uses the exact panel of ``src/run.py`` (30 units, 10 treated, 20 periods,
treatment at period 12, true effect +2.0, seed 0). Coefficients and CIs come
from ``event_study``; the title's pre-trend p-value, post-period average and
2x2 ATT are computed from that fit and ``did_2x2``.

Run:  python case-studies/03-diff-in-diff/docs/make_hero.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from did import did_2x2, event_study  # noqa: E402
from did_simulate import simulate_did_panel  # noqa: E402

OUT = Path(__file__).resolve().parent / "hero.png"

# Same settings as src/run.py.
N_UNITS = 30
N_TREATED = 10
N_PERIODS = 20
TREATMENT_PERIOD = 12
TRUE_EFFECT = 2.0
SEED = 0


def main() -> None:
    df = simulate_did_panel(
        n_units=N_UNITS,
        n_treated=N_TREATED,
        n_periods=N_PERIODS,
        treatment_period=TREATMENT_PERIOD,
        true_effect=TRUE_EFFECT,
        seed=SEED,
    )
    result = event_study(df, treatment_period=TREATMENT_PERIOD)
    att = did_2x2(df)

    coefs = result.coefs
    et = coefs["relative_time"].to_numpy()
    c = coefs["coef"].to_numpy()
    lo = coefs["ci_low"].to_numpy()
    hi = coefs["ci_high"].to_numpy()
    post = c[et >= 0]
    p_pre = result.parallel_trends_pvalue
    pre_text = "no evidence of pre-trends" if p_pre > 0.05 else "pre-trends detected"

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.errorbar(et, c, yerr=[c - lo, hi - c], fmt="o", color="#2ca02c",
                capsize=4, lw=1.6, markersize=7, label="Coefficient (95% CI)")
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(TRUE_EFFECT, color="grey", lw=1, ls=":", label=f"True effect {TRUE_EFFECT:+.1f}")
    ax.axvline(-0.5, color="black", lw=0.8, ls="--", alpha=0.5)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Event time (periods from treatment)")
    ax.set_ylabel("DiD coefficient")
    ax.set_title(
        f"Case 03: Event-study DiD ({N_UNITS} units, {N_TREATED} treated, seed {SEED})\n"
        f"Leads: {pre_text} (F-test p={p_pre:.2f}). "
        f"Lags average {post.mean():+.2f} (range {post.min():+.2f} to {post.max():+.2f}); "
        f"2x2 ATT {att.att:+.2f}"
    )
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT, dpi=140, bbox_inches="tight", metadata={"Software": None})
    print(f"pre-trend p {p_pre:.4f}, post mean {post.mean():.3f}, "
          f"range {post.min():.3f}..{post.max():.3f}, 2x2 ATT {att.att:.3f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
