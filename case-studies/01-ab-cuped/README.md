# Case Study 01: A/B Test with CUPED Variance Reduction

**Method:** Regression-adjusted A/B analysis using a pre-experiment covariate.
**Paper:** Deng, Xu, Kohavi, Walker (2013), *Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data.*

![hero](docs/hero.png)

## TL;DR

On a simulated streaming A/B test (N=20,000, true effect = +3 minutes watched), CUPED cut the standard error of the treatment effect by 28.5% (the outcome variance by 49%). That is roughly **2× more statistical power for free**, just from using pre-experiment engagement as a covariate.

## Business framing

At companies like Netflix, YouTube, or Spotify, most treatment effects of interest are small (0.5%-2% lifts on core engagement metrics). With tens of millions of users, those effects are detectable, but every week of experiment time is expensive, and experiments block the release pipeline behind them.

Variance reduction is the cheapest lever you have. It doesn't change the estimand; it just shrinks the confidence interval around it.

## Method

For each user *i* with outcome *Yᵢ* (minutes watched during experiment) and pre-experiment covariate *Xᵢ* (minutes watched in the 14 days before), define:

$$Y^{\text{cuped}}_i = Y_i - \theta \cdot (X_i - \bar{X})$$

where $\theta = \text{Cov}(Y, X) / \text{Var}(X)$ is estimated on the pooled sample.

Because the experiment is randomized, $X$ is independent of treatment assignment. Subtracting $\theta(X_i - \bar{X})$ is therefore an unbiased transformation of the outcome, and it reduces variance by a factor of $(1 - \rho^2)$ where $\rho = \text{Corr}(Y, X)$.

Run a standard two-sample test on $Y^{\text{cuped}}$ to get the treatment effect.

### Power / MDE planning with CUPED

Before an experiment launches, the question is almost always *"how long do we need to run?"* Case 01 ships a small planning helper in `src/power.py`:

- `required_n_per_arm(mde, sigma, rho, alpha, power)`: the classical two-sample sample-size formula, scaled by $(1 - \rho^2)$ when a CUPED covariate is available.
- `mde_at_n(n_per_arm, sigma, rho, alpha, power)` answers the inverse question. At your planned N, what MDE can you detect?
- `cuped_power_summary(...)` puts naive and CUPED required N side by side, plus the absolute/percent saving.
- `mde_vs_rho(...)` / `plot_mde_vs_rho(...)` sweep $\rho$ to show the shrinking MDE curve that anchors the conversation with PMs ("every +0.1 in pre-period correlation buys us X more sensitivity").

```python
from power import cuped_power_summary, plot_mde_vs_rho

cuped_power_summary(mde=0.1, sigma=1.0, rho=0.6)
# -> {'n_naive_per_arm': 1570, 'n_cuped_per_arm': 1005,
#     'absolute_saving': 565, 'percent_reduction': 0.360, ...}

import matplotlib.pyplot as plt
plot_mde_vs_rho(n_per_arm=5000, sigma=1.0)
plt.savefig("mde_vs_rho.png")
```

Rule of thumb: CUPED at $\rho = 0.7$ cuts required sample size by about 50%, at $\rho = 0.8$ by about 65%. If the pre-period covariate has $\rho < 0.3$ the savings aren't worth the plumbing.

## How to reproduce

```bash
cd case-studies/01-ab-cuped
python src/run.py
```

With the default seed, the script prints the naive Welch result, the CUPED result, and three diagnostics: the theoretical variance reduction `1 - ρ²`, the observed SE ratio, and the equivalent sample-size multiplier.

## Results (typical run, ρ ≈ 0.7)

| Method | SE |
|--------|----|
| Naive Welch t-test | ~0.57 |
| CUPED (θ ≈ 0.70) | ~0.41 |

- **Point estimates agree** between the two methods (they estimate the same ATE; CUPED just has lower variance).
- **Standard error drops by 28.5%** with ρ ≈ 0.7, matching the theoretical `√(1 - ρ²) ≈ 0.71`.
- **Sample-size equivalent: ~2×.** The same decision could be made with half as many users, or equivalently in half the time.

Cross-seed unbiasedness is exercised in `tests/test_cuped.py::test_cuped_unbiased_across_seeds`, which averages 100 simulated experiments.

## When CUPED helps (and when it doesn't)

| Scenario | CUPED useful? |
|----------|---------------|
| Pre-covariate strongly correlated with outcome (ρ > 0.5) | ✅ Yes, big wins |
| No pre-period data available (new users) | ❌ Theta = 0, no gain |
| Binary or very skewed outcomes | ⚠️ Marginal; consider stratification instead |
| Novelty effects (pre-period not representative) | ⚠️ Bias risk if correlation breaks down |
| Small samples (n < 1,000) | ⚠️ Theta estimation itself becomes noisy |

## Limitations & what I'd do next

1. **The SE reduction is from one seed.** Bias is already checked across 100 seeds (`test_cuped_unbiased_across_seeds`), but the 28.5% SE cut is a single run. Reporting the distribution of the SE ratio across seeds is still open.
2. **Homogeneous treatment effect.** In reality, effects are heterogeneous. CUPED still gives unbiased ATE, but combining with CATE estimation (e.g., causal forests) is the richer story.
3. **Ratio metrics.** Real product metrics (minutes/DAU, revenue/session) are ratios and need a delta-method variance (Deng, Knoblich, Lu 2018). That estimator lives in [`experiment-toolkit/src/experiment_toolkit/ratio.py`](https://github.com/wavde/experiment-toolkit/blob/main/src/experiment_toolkit/ratio.py); combining it with CUPED in this case is still open.
4. **Stratified CUPED.** In multi-country rollouts, stratifying $\theta$ by segment can squeeze additional variance reduction.
5. **Real-data replication.** Next step is porting this to the [Criteo Uplift dataset](https://ailab.criteo.com/criteo-uplift-prediction-dataset/) for a non-simulated demonstration.

CUPED inside a sequential test is already covered: see `msprt_cuped` in [case 05](../05-sequential-testing/).

## References

- Deng, Xu, Kohavi, Walker (2013). *KDD.*
- Kohavi, Tang, Xu (2020). *Trustworthy Online Controlled Experiments.* Chapter 18.
- Xie, Aurisset (2016). *Improving the Sensitivity of Online Controlled Experiments: Case Studies at Netflix.*
