"""Generate the hero chart shown in README.md.

A 2x2 panel drawn from four of the case studies. Every number is computed at
run time by the case's own code with the settings of its ``run.py``:
  (1) CUPED, case 01: ``simulate_experiment(n=20_000, true_effect=3.0,
      correlation=0.7, seed=42)``; effect SEs from ``naive_ab_test`` and
      ``cuped_ab_test``.
  (2) Synthetic control, case 02: the California Proposition 99 replication
      if ``california/data/smoking.csv`` is cached (run
      ``california/run_california.py`` once to fetch it), otherwise the
      simulated panel of ``src/run.py`` (seed 0). The panel title says which.
      Fit from ``fit_synthetic_control``; p-value from ``in_space_placebo`` and
      ``placebo_pvalue`` with their default filter.
  (3) Difference-in-differences, case 03: the ``src/run.py`` panel (30 units,
      10 treated, true effect +2.0, seed 0); coefficients and 95% CIs from
      ``event_study``, pre-trend p-value from its leads F-test.
  (4) Propensity weighting, case 04: ``simulate_observational(n=5000,
      true_effect=50.0, seed=0)`` and ``estimate_propensity``, with the ATT
      weights of ``ipw_att`` (treated 1, controls e/(1-e)); estimate from
      ``ipw_att``.

Run:  python scripts/make_hero.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "case-studies"
OUT = ROOT / "docs" / "hero.png"
CALIFORNIA_DATA = CASES / "02-synthetic-control" / "california" / "data" / "smoking.csv"

for case in ("01-ab-cuped", "02-synthetic-control", "03-diff-in-diff", "04-propensity-score"):
    sys.path.insert(0, str(CASES / case / "src"))

from cuped import cuped_ab_test, naive_ab_test  # noqa: E402
from cuped_simulate import simulate_experiment  # noqa: E402
from did import did_2x2, event_study  # noqa: E402
from did_simulate import simulate_did_panel  # noqa: E402
from psm import estimate_propensity, ipw_att  # noqa: E402
from psm_simulate import simulate_observational  # noqa: E402
from sc_simulate import simulate_panel  # noqa: E402
from synthetic_control import (  # noqa: E402
    fit_synthetic_control,
    in_space_placebo,
    placebo_pvalue,
)


def panel_cuped(ax: plt.Axes) -> None:
    df = simulate_experiment(n=20_000, true_effect=3.0, correlation=0.7, seed=42)
    naive = naive_ab_test(df, outcome="minutes", treatment="treatment")
    cuped = cuped_ab_test(df, outcome="minutes", treatment="treatment", covariate="pre_minutes")
    ses = [naive.std_error, cuped.std_error]
    ratio = cuped.std_error / naive.std_error
    ax.bar(["Welch t-test", "CUPED"], ses, color=["#c7c7c7", "#1f77b4"])
    for i, v in enumerate(ses):
        ax.text(i, v * 1.02, f"{v:.3f}", ha="center", fontsize=10)
    ax.set_ylim(0, max(ses) * 1.2)
    ax.set_ylabel("Standard error of the effect (minutes)")
    ax.set_title(
        f"CUPED (case 01, N={len(df):,})\n"
        f"SE {(1 - ratio) * 100:.1f}% smaller, worth {1 / ratio**2:.2f}x the sample size"
    )
    ax.grid(True, axis="y", alpha=0.3)


def _synth_data() -> tuple[str, np.ndarray, np.ndarray, np.ndarray, list[str], int, str]:
    if CALIFORNIA_DATA.exists():
        df = pd.read_csv(CALIFORNIA_DATA)
        df["year"] = df["year"].astype(int)
        wide = df.pivot(index="year", columns="state", values="cigsale").sort_index()
        treated = "California"
        x = wide.index.to_numpy()
        pre = int(np.sum(x < 1989))
        label = "California Prop 99 data"
        unit = " packs/capita/yr"
    else:
        panel = simulate_panel(n_units=20, n_periods=30, pre_periods=20, treated_idx=0,
                               true_effect=-5.0, seed=0)
        wide = panel.pivot(index="period", columns="unit", values="y").sort_index()
        treated = "country_00"
        x = wide.index.to_numpy()
        pre = 20
        label = "simulated panel, seed 0"
        unit = ""
    donors = [c for c in wide.columns if c != treated]
    return (label, x, wide[treated].to_numpy(dtype=float), wide[donors].to_numpy(dtype=float),
            donors, pre, unit)


def panel_synth(ax: plt.Axes) -> None:
    label, x, y1, Y0, donors, pre, unit = _synth_data()
    result = fit_synthetic_control(y1, Y0, pre_periods=pre, donor_names=donors)
    names = ["treated", *donors]
    placebos = in_space_placebo(np.column_stack([y1, Y0]), pre_periods=pre, unit_names=names)
    pval = placebo_pvalue(placebos, "treated")

    ax.plot(x, y1, color="#d62728", lw=2, label="Treated unit")
    ax.plot(x, result.y_synthetic, color="#1f77b4", lw=2, ls="--", label="Synthetic control")
    ax.axvline(x[pre], color="black", lw=1, alpha=0.5)
    ax.fill_between(x, y1, result.y_synthetic, where=x >= x[pre], alpha=0.2, color="#d62728")
    ax.set_xlabel("Year" if "California" in label else "Period")
    ax.set_ylabel("Outcome")
    ax.set_title(
        f"Synthetic control (case 02, {label})\n"
        f"ATT {result.att:+.1f}{unit}, placebo p = {pval:.2f}"
    )
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(True, alpha=0.3)


def panel_did(ax: plt.Axes) -> None:
    true_effect = 2.0
    panel = simulate_did_panel(n_units=30, n_treated=10, n_periods=20, treatment_period=12,
                               true_effect=true_effect, seed=0)
    es = event_study(panel, treatment_period=12)
    att = did_2x2(panel)
    co = es.coefs
    et = co["relative_time"].to_numpy()
    c = co["coef"].to_numpy()
    ax.errorbar(et, c, yerr=[c - co["ci_low"].to_numpy(), co["ci_high"].to_numpy() - c],
                fmt="o", color="#2ca02c", capsize=3, lw=1.3, markersize=5)
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(true_effect, color="grey", lw=1, ls=":")
    ax.axvline(-0.5, color="black", lw=0.8, ls="--", alpha=0.5)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Event time (periods from treatment)")
    ax.set_ylabel("Coefficient (95% CI)")
    ax.set_title(
        f"Event-study DiD (case 03)\n"
        f"2x2 ATT {att.att:+.2f} (true {true_effect:+.1f}), "
        f"pre-trend p = {es.parallel_trends_pvalue:.2f}"
    )
    ax.grid(True, alpha=0.3)


def panel_psm(ax: plt.Axes) -> None:
    true_effect = 50.0
    X, T, Y, _ = simulate_observational(n=5000, true_effect=true_effect, seed=0)
    ps = estimate_propensity(X, T)
    naive = float(Y[T == 1].mean() - Y[T == 0].mean())
    ipw = ipw_att(X, T, Y)
    w_control = ps[T == 0] / (1 - ps[T == 0])
    bins = np.linspace(0, 1, 40)
    ax.hist(ps[T == 1], bins=bins, alpha=0.6, color="#d62728", label="Treated", density=True)
    ax.hist(ps[T == 0], bins=bins, alpha=0.6, color="#1f77b4", label="Control", density=True)
    weighted, _ = np.histogram(ps[T == 0], bins=bins, weights=w_control, density=True)
    centers = 0.5 * (bins[1:] + bins[:-1])
    ax.plot(centers, weighted, color="black", lw=2, label="Control, weighted e/(1-e)")
    ax.set_xlabel("Propensity score")
    ax.set_ylabel("Density")
    ax.set_title(
        f"Propensity weighting (case 04)\n"
        f"naive {naive:+.1f}, IPW ATT {ipw:+.1f} (true {true_effect:+.0f})"
    )
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)


def main() -> None:
    n_cases = sum(1 for p in CASES.iterdir() if p.is_dir() and (p / "README.md").is_file())
    panels = (panel_cuped, panel_synth, panel_did, panel_psm)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for draw, ax in zip(panels, axes.flat, strict=True):
        draw(ax)
    fig.suptitle(
        f"causal-inference-playbook: {len(panels)} of the {n_cases} case studies, "
        "each panel computed by the case's own code",
        fontsize=13, y=1.00,
    )
    fig.tight_layout()
    fig.savefig(OUT, dpi=140, bbox_inches="tight", metadata={"Software": None})
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
